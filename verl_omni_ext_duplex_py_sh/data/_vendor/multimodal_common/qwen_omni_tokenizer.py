"""Shared token contract; concrete wrappers retain their constructor behavior."""

class QwenOmniTokenizerMixin:
    _QWEN_OMNI_TTS_IDS = {'<tts_pad>': 248072, '<tts_text_bos>': 248073, '<tts_text_eod>': 248074}
    _QWEN_OMNI_REQUIRED = ('<|vision_start|>', '<|vision_end|>', '<|image_pad|>', '<|audio_pad|>', '<|object_ref_start|>', '<|object_ref_end|>', '<tts_pad>', '<tts_text_bos>', '<tts_text_eod>')

    def _set_legacy_special_tokens(self):
        self.im_start, self.im_end = ('<image>', '</image>')
        self.ref_start, self.ref_end = ('<ref>', '</ref>')
        self.box_start, self.box_end = ('<box>', '</box>')
        self.quad_start, self.quad_end = ('<quad>', '</quad>')
        self.slice_start, self.slice_end = ('<slice>', '</slice>')
        self.im_id_start, self.im_id_end = ('<image_id>', '</image_id>')
        for name in ('image_pad', 'video_pad', 'audio_pad', 'tts_bos', 'tts_eos', 'tts_pad'):
            self.__dict__.pop(name, None)

    def set_qwen_omni_contract(self, enabled: bool):
        """Apply the selected model contract; never infer it from vocabulary."""
        self.qwen_omni_tokens = bool(enabled)
        self.formtrain_native_vision = bool(enabled)
        if not enabled:
            self._tokenizer = self._legacy_backend
            self.unk_token = self._legacy_unk_token
            self.__dict__.pop('omni_serialized_backend_path', None)
            self._set_legacy_special_tokens()
            return self
        from mindspeed_mm.data.minicpm_o.tokenizer_backend import restore_serialized_backend
        restore_serialized_backend(self, self._tokenizer_init_kwargs)
        if self.unk_token is None:
            if '<unk>' not in self.get_vocab():
                raise ValueError('Qwen Omni tokenizer lacks <unk>')
            self.unk_token = '<unk>'
        unresolved = [token for token in self._QWEN_OMNI_REQUIRED if self.convert_tokens_to_ids(token) in (None, self.unk_token_id)]
        wrong_ids = {token: (self.convert_tokens_to_ids(token), expected) for token, expected in self._QWEN_OMNI_TTS_IDS.items() if self.convert_tokens_to_ids(token) != expected}
        if unresolved or wrong_ids:
            raise ValueError(f'Qwen Omni token contract failed: unresolved={unresolved}, wrong_ids={wrong_ids}')
        self.im_start, self.im_end = ('<|vision_start|>', '<|vision_end|>')
        self.image_pad, self.video_pad, self.audio_pad = ('<|image_pad|>', '<|video_pad|>', '<|audio_pad|>')
        self.ref_start, self.ref_end = ('<|object_ref_start|>', '<|object_ref_end|>')
        self.box_start, self.box_end = ('<|box_start|>', '<|box_end|>')
        self.quad_start, self.quad_end = ('<|quad_start|>', '<|quad_end|>')
        self.slice_start, self.slice_end = ('<slice>', '</slice>')
        self.im_id_start, self.im_id_end = ('<image_id>', '</image_id>')
        self.tts_bos, self.tts_eos, self.tts_pad = ('<tts_text_bos>', '<tts_text_eod>', '<tts_pad>')
        return self

    @property
    def eos_id(self):
        return self.eos_token_id

    @property
    def bos_id(self):
        return self.bos_token_id

    @property
    def unk_id(self):
        return self.unk_token_id

    @property
    def im_start_id(self):
        return self.convert_tokens_to_ids(self.im_start)

    @property
    def im_end_id(self):
        return self.convert_tokens_to_ids(self.im_end)

    @property
    def image_pad_id(self):
        return self.convert_tokens_to_ids(getattr(self, 'image_pad', self.unk_token))

    @property
    def audio_pad_id(self):
        return self.convert_tokens_to_ids(getattr(self, 'audio_pad', self.unk_token))

    @property
    def slice_start_id(self):
        from mindspeed_mm.data.minicpm_o.tokenizer_backend import optional_boundary_id
        return optional_boundary_id(self, self.slice_start)

    @property
    def slice_end_id(self):
        from mindspeed_mm.data.minicpm_o.tokenizer_backend import optional_boundary_id
        return optional_boundary_id(self, self.slice_end)

    @property
    def im_id_start_id(self):
        from mindspeed_mm.data.minicpm_o.tokenizer_backend import optional_boundary_id
        return optional_boundary_id(self, self.im_id_start)

    @property
    def im_id_end_id(self):
        from mindspeed_mm.data.minicpm_o.tokenizer_backend import optional_boundary_id
        return optional_boundary_id(self, self.im_id_end)

    @property
    def newline_id(self):
        return self.convert_tokens_to_ids('\n')

    @staticmethod
    def escape(text: str) -> str:
        return text

    @staticmethod
    def unescape(text: str) -> str:
        return text
