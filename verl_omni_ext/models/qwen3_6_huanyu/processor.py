"""Huanyu training processor; never use the checkpoint's old 128-bin auto_map.

The historical ``load_huanyu_processor`` helper remains available for inspecting
legacy exports. Training must use ``build_huanyu_processor``: it combines the
Qwen vision frontend and tokenizer with the active vLLM-Omni Huanyu frontend.
"""

import importlib
import hashlib
import inspect
import json
import os
from pathlib import Path
import types

import numpy as np
import torch

from .audio_chunking import AUDIO_CHUNK_POLICY, prepare_audio_waveform


IMAGE_PATTERN = "(<image>./</image>)"
AUDIO_PATTERN = "(<audio>./</audio>)"
VIDEO_PATTERN = "(<video>./</video>)"


def _get(value, key, default=None):
    return value.get(key, default) if isinstance(value, dict) else getattr(value, key, default)


def _token_id(tokenizer, token, expected=None):
    ids = tokenizer.encode(token, add_special_tokens=False)
    if len(ids) != 1 or ids[0] < 0:
        raise ValueError(f"Huanyu marker {token!r} must encode to exactly one token, got {ids}")
    if expected is not None and int(ids[0]) != int(expected):
        raise ValueError(f"Huanyu marker {token!r}: tokenizer id {ids[0]} != config id {expected}")
    return int(ids[0])


def _items(value):
    if value is None:
        return []
    return list(value) if isinstance(value, (tuple, list)) else [value]


class HuanyuProcessor:
    """One trajectory at a time, matching AgentLoop's processor contract.

    Images keep Qwen spatial grids; videos pair adjacent frames before encoding.
    Audio placeholders
    are expanded per 30-second chunk, using processed frame lengths, then rescanned
    from the actual token IDs when the training batch is assembled.
    A nonempty zero-token tail is extended with silence to one full token group.
    """

    _huanyu_training_processor = True
    audio_chunk_seconds = 30
    audio_encoder_downsample = 4
    audio_projector_downsample = 2

    def __init__(self, tokenizer, image_processor, audio_frontend, config, audio_preprocessor):
        self.tokenizer = tokenizer
        self.image_processor = image_processor
        self.audio_frontend = audio_frontend
        self.config = config
        self.audio_preprocessor = dict(audio_preprocessor)
        self.chat_template = getattr(tokenizer, "chat_template", None)
        self.embedding_cache = None
        # 引擎产出的逐 unit 音频 embedding（rollout 写、训练读）；为空表示关闭。
        self.engine_embedding_cache = None
        self.sampling_rate = int(audio_preprocessor["sampling_rate"])
        self.feature_size = int(audio_preprocessor["feature_size"])
        self.n_fft = int(audio_preprocessor.get("n_fft", 400))
        self.hop_length = int(audio_preprocessor.get("hop_length", 160))
        self.audio_n_fft = self.n_fft
        self.audio_hop_length = self.hop_length
        self.spatial_merge_size = int(_get(_get(config, "vision_config"), "spatial_merge_size", 2))
        self.audio_start_token_id = _token_id(tokenizer, "<|audio_start|>", _get(config, "audio_start_token_id"))
        self.audio_end_token_id = _token_id(tokenizer, "<|audio_end|>", _get(config, "audio_end_token_id"))
        self.audio_placeholder_token_id = _token_id(tokenizer, "<unk>")
        self.image_token_id = _token_id(tokenizer, "<|image_pad|>", _get(config, "image_token_id"))
        self.vision_start_token_id = _token_id(tokenizer, "<|vision_start|>", _get(config, "vision_start_token_id"))
        self.vision_end_token_id = _token_id(tokenizer, "<|vision_end|>", _get(config, "vision_end_token_id"))

    def save_pretrained(self, save_directory, **kwargs):
        """Save preprocessing artifacts for verl's FSDP checkpoint manager.

        The manager saves the trained model config and weights separately. Do
        not overwrite them with this processor's original checkpoint config.
        Reload these artifacts through ``build_huanyu_processor`` with the
        Huanyu plugin installed, just as for the original checkpoint. Runtime
        cache readers and bound AgentLoop/RoPE methods are not serialized.
        """
        if kwargs.get("push_to_hub", False):
            raise ValueError("HuanyuProcessor.save_pretrained supports local checkpoint saving only")
        directory = Path(save_directory)
        directory.mkdir(parents=True, exist_ok=True)
        # Preserve the full declarative frontend contract, including optional
        # FFT/hop and token-rate settings. The native frontend is not an HF
        # FeatureExtractionMixin and cannot be saved via save_pretrained.
        audio_json = json.dumps(self.audio_preprocessor, ensure_ascii=False, indent=2) + "\n"
        saved = list(self.tokenizer.save_pretrained(str(directory), **kwargs) or ())
        saved.extend(self.image_processor.save_pretrained(str(directory), **kwargs) or ())
        audio_path = directory / "audio_preprocessor_config.json"
        audio_path.write_text(audio_json, encoding="utf-8")
        saved.append(str(audio_path))

        from .training_logging import get_training_logger

        get_training_logger(__name__).info(
            "[huanyu-processor] saved tokenizer, image processor and audio frontend config to %s", directory
        )
        return saved

    def apply_chat_template(self, messages, **kwargs):
        flattened = []
        for message in messages:
            content = message.get("content")
            if not isinstance(content, list):
                flattened.append(message)
                continue
            parts = []
            for item in content:
                kind = item.get("type")
                if kind == "text":
                    parts.append(item.get("text", ""))
                elif kind == "image":
                    parts.append(IMAGE_PATTERN)
                elif kind == "audio":
                    parts.append(AUDIO_PATTERN)
                elif kind == "video":
                    from .dataset import video_prompt_parts
                    parts.extend(video_prompt_parts(item, self.sampling_rate))
                else:
                    raise ValueError(f"Unsupported Huanyu message item {kind!r}")
            flattened.append({**message, "content": "\n".join(parts)})
        return self.tokenizer.apply_chat_template(flattened, **kwargs)

    def _audio(self, audios, sampling_rate, *, length_only=False):
        if int(sampling_rate) != self.sampling_rate:
            raise ValueError(f"Huanyu expects {self.sampling_rate} Hz waveforms, got {sampling_rate}")
        features, lengths, groups = [], [], []
        for source_index, source in enumerate(_items(audios)):
            waveform, plan = prepare_audio_waveform(
                source, sampling_rate=self.sampling_rate, n_fft=self.n_fft, hop_length=self.hop_length,
                chunk_seconds=self.audio_chunk_seconds, encoder_downsample=self.audio_encoder_downsample,
                projector_downsample=self.audio_projector_downsample,
            )
            padding = sum(part.padding_samples for part in plan)
            if padding:
                from .training_logging import get_training_logger

                get_training_logger(__name__).info(
                    "[huanyu-audio-padding] policy=%s source_index=%d original_samples=%d "
                    "added_samples=%d tail_frames=%d tail_tokens=%d",
                    AUDIO_CHUNK_POLICY, source_index, len(waveform) - padding,
                    padding, plan[-1].frames, plan[-1].tokens,
                )
            tokens = []
            for part in plan:
                chunk = waveform[part.offset:part.offset + part.processed_samples]
                frames, count = part.frames, part.tokens
                if length_only:
                    tokens.append(count)
                    continue
                feat, actual_frames = self.audio_frontend.extract_fbank(chunk)
                if tuple(feat.shape) != (self.feature_size, frames) or int(actual_frames) != frames:
                    raise ValueError(f"Huanyu frontend returned {tuple(feat.shape)}, expected {(self.feature_size, frames)}")
                if not torch.isfinite(feat).all():
                    raise ValueError("Huanyu fbank contains NaN/Inf")
                features.append(feat.float().contiguous())
                lengths.append(frames)
                tokens.append(count)
            groups.append(tokens)
        return features, torch.tensor(lengths, dtype=torch.long), groups

    def has_short_audio_chunk(self, audios):
        """Only empty audio is unprocessable; short nonempty tails are padded."""
        return any(len(source) == 0 for source in _items(audios))

    def _vision(self, images):
        images = _items(images)
        if not images:
            return {}
        result = dict(self.image_processor(images=images, return_tensors="pt"))
        grids = result.get("image_grid_thw")
        pixels = result.get("pixel_values")
        if grids is None or pixels is None or tuple(grids.shape) != (len(images), 3):
            raise ValueError("Qwen vision processor must return pixel_values and one image_grid_thw per image")
        return {"pixel_values": pixels, "image_grid_thw": grids.long()}

    def _video(self, videos):
        from .video_frontend import preprocess_video_frames

        if not _items(videos):
            return {}
        # Resolve only when video is present, so old audio-only exports remain
        # usable. A video token must never silently become the unknown token.
        self.video_token_id = _token_id(self.tokenizer, "<|video_pad|>", _get(self.config, "video_token_id"))
        vision_config = _get(self.config, "vision_config")
        for field, processor_field in (("patch_size", "patch_size"), ("temporal_patch_size", "temporal_patch_size"),
                                       ("spatial_merge_size", "merge_size")):
            expected = _get(vision_config, field)
            actual = getattr(self.image_processor, processor_field, None)
            if expected is not None and actual != expected:
                raise ValueError(f"Huanyu video {field}: processor {actual} != encoder {expected}")
        return preprocess_video_frames(self.image_processor, videos)

    @staticmethod
    def _replace(text, pattern, replacements):
        if text.count(pattern) != len(replacements):
            raise ValueError(f"Huanyu {pattern}: prompt has {text.count(pattern)} placeholders but {len(replacements)} media items")
        for replacement in replacements:
            text = text.replace(pattern, replacement, 1)
        return text

    def __call__(self, text, images=None, videos=None, audios=None, audio=None,
                 sampling_rate=16000, return_tensors="pt", huanyu_length_only=False, **kwargs):
        texts = [text] if isinstance(text, str) else list(text)
        if len(texts) != 1:
            raise ValueError("HuanyuProcessor supports one trajectory per call; AgentLoop handles batching")
        if audios is not None and audio is not None:
            raise ValueError("Supply either audio or audios, not both")
        audio_features, audio_lengths, groups = self._audio(audios if audios is not None else audio, sampling_rate, length_only=huanyu_length_only)
        vision = {**self._vision(images), **self._video(videos)}
        image_spans = []
        for grid in vision.get("image_grid_thw", []):
            patches = int(grid.prod())
            merge = self.spatial_merge_size ** 2
            if patches % merge:
                raise ValueError("Vision grid is not divisible by the configured spatial merge")
            image_spans.append("<|vision_start|>" + "<|image_pad|>" * (patches // merge) + "<|vision_end|>")
        rendered = self._replace(texts[0], IMAGE_PATTERN, image_spans)
        from .video_frontend import video_placeholder
        video_spans = [video_placeholder(grid, self.spatial_merge_size)
                       for grid in vision.get("video_grid_thw", [])]
        rendered = self._replace(rendered, VIDEO_PATTERN, video_spans)
        audio_spans = ["".join("<|audio_start|>" + "<unk>" * n + "<|audio_end|>" for n in group) for group in groups]
        rendered = self._replace(rendered, AUDIO_PATTERN, audio_spans)
        encoded = dict(self.tokenizer(rendered, add_special_tokens=False, return_tensors=return_tensors))
        if huanyu_length_only:
            return encoded
        encoded.update(vision)
        encoded.update(self._bound_inputs(encoded["input_ids"], audio_features, audio_lengths, groups, vision))
        self._use_embedding_cache(encoded, vision, audio_features, audio_lengths)
        return encoded

    def _use_embedding_cache(self, inputs, vision, features, lengths, groups=None, engine_ctx=None):
        """Keep grids/token spans, replace only training encoder inputs.

        Raw images and waveforms remain in AgentLoop multi_modal_data for rollout.
        Missing entries are fatal; never mix cache hits with online fallbacks.

        ``engine_ctx`` 存在时优先使用引擎产出的逐 unit 音频 embedding：这样训练侧
        的音频特征与 rollout 引擎完全一致，而不是离线前端重算的近似值。
        """
        if engine_ctx is not None:
            self._use_engine_embedding_cache(inputs, vision, features, lengths, groups, engine_ctx)
            return
        cache = self.embedding_cache
        if cache is None:
            return
        from .cache import audio_key, vision_key, split_vision_inputs

        hidden = int(_get(_get(self.config, "text_config"), "hidden_size"))
        audio_embeds = [cache.get("audio", audio_key(feat, int(length)),
                                 expected_tokens=((int(length) + 3) // 4) // 2, hidden_size=hidden)
                        for feat, length in zip(features, lengths)]
        image_embeds = []
        if "image_grid_thw" in vision:
            for pixels, grid in split_vision_inputs(vision["pixel_values"], vision["image_grid_thw"]):
                image_embeds.append(cache.get(
                    "vision", vision_key(pixels, grid),
                    expected_tokens=int(grid.prod()) // self.spatial_merge_size ** 2, hidden_size=hidden,
                ))
        video_embeds = []
        if "video_grid_thw" in vision:
            for pixels, grid in split_vision_inputs(vision["pixel_values_videos"], vision["video_grid_thw"]):
                video_embeds.append(cache.get(
                    "vision", vision_key(pixels, grid),
                    expected_tokens=int(grid.prod()) // self.spatial_merge_size ** 2, hidden_size=hidden,
                ))
        inputs.pop("huanyu_audio_features", None)
        inputs.pop("pixel_values", None)
        inputs.pop("pixel_values_videos", None)
        inputs.update(
            huanyu_cached_audio_embeds=audio_embeds,
            huanyu_cached_vision_embeds=image_embeds,
            huanyu_cached_image_counts=torch.tensor([len(image_embeds)], dtype=torch.long),
            huanyu_cached_video_embeds=video_embeds,
            huanyu_cached_video_counts=torch.tensor([len(video_embeds)], dtype=torch.long),
            huanyu_cache_enabled=torch.ones(1, dtype=torch.long),
        )

    def _use_engine_embedding_cache(self, inputs, vision, features, lengths, groups, engine_ctx):
        """用引擎 rollout 时产出的逐 unit 音频 embedding 替换训练侧编码器输入。

        严格模式：每个 item 必须恰好一个 30 s 以内的 chunk（双工 unit 1 s、ref 通常
        <30 s），缓存缺失或形状不符直接报错，绝不回退到离线前端。
        """
        from . import engine_cache

        root = self.engine_embedding_cache
        if not root:
            raise ValueError("engine audio cache is not configured")
        if vision:
            raise ValueError("Huanyu engine audio cache supports audio-only samples")
        if groups is None or len(groups) != len(features) or len(lengths) != len(features):
            raise ValueError(
                "Huanyu engine audio cache requires one feature entry per audio item; "
                f"groups={None if groups is None else len(groups)} features={len(features)} lengths={len(lengths)}"
            )
        waveform_sha = engine_ctx.get("waveform_sha256")
        if not isinstance(waveform_sha, str) or not waveform_sha:
            raise ValueError("Huanyu engine audio cache requires duplex_waveform_sha256")
        ref_sha = engine_ctx.get("ref_audio_sha256")
        ref_sha = ref_sha if isinstance(ref_sha, str) and ref_sha else None
        hidden = int(_get(_get(self.config, "text_config"), "hidden_size"))
        audio_embeds = []
        for item_index, chunks in enumerate(groups):
            if len(chunks) != 1:
                raise ValueError(
                    "Huanyu engine audio cache requires exactly one chunk per audio item; "
                    f"item {item_index} has chunks={chunks}"
                )
            tokens = int(chunks[0])
            frames = int(lengths[item_index])
            expected_tokens = ((frames + 3) // 4) // 2
            if expected_tokens != tokens:
                raise ValueError(
                    f"Huanyu engine audio cache item {item_index}: span tokens {tokens} != "
                    f"frame-derived tokens {expected_tokens} (frames={frames})"
                )
            if item_index == 0 and ref_sha is not None:
                key = engine_cache.ref_key(ref_sha)
            else:
                unit_index = item_index - (1 if ref_sha is not None else 0)
                key = engine_cache.unit_key(waveform_sha, unit_index)
            audio_embeds.append(
                engine_cache.read_entry(root, key, expected_tokens=tokens, hidden_size=hidden)
            )
        if not getattr(self, "_engine_cache_read_reported", False):
            print(
                f"[huanyu-engine-cache] training read: items={len(audio_embeds)} "
                f"ref={'yes' if ref_sha else 'no'} "
                f"tokens={[int(embedding.shape[0]) for embedding in audio_embeds[:6]]} "
                f"total_tokens={sum(int(embedding.shape[0]) for embedding in audio_embeds)} "
                f"waveform={waveform_sha[:12]}",
                flush=True,
            )
            self._engine_cache_read_reported = True
        inputs.pop("huanyu_audio_features", None)
        inputs.update(
            huanyu_cached_audio_embeds=audio_embeds,
            huanyu_cached_vision_embeds=[],
            huanyu_cached_image_counts=torch.tensor([0], dtype=torch.long),
            huanyu_cached_video_embeds=[],
            huanyu_cached_video_counts=torch.tensor([0], dtype=torch.long),
            huanyu_cache_enabled=torch.ones(1, dtype=torch.long),
        )

    def _bound_inputs(self, input_ids, features, lengths, groups, vision):
        from .audio_alignment import find_audio_bounds
        ids = torch.as_tensor(input_ids).reshape(-1)
        audio_bounds = find_audio_bounds(
            ids, [n for group in groups for n in group],
            start_token_id=self.audio_start_token_id, end_token_id=self.audio_end_token_id,
            placeholder_token_id=self.audio_placeholder_token_id,
        )
        image_bounds, start = [], None
        for index, token in enumerate(ids.tolist()):
            if token == self.image_token_id:
                start = index if start is None else start
            elif start is not None:
                image_bounds.append((start, index))
                start = None
        if start is not None:
            image_bounds.append((start, len(ids)))
        expected = [int(grid.prod()) // self.spatial_merge_size ** 2 for grid in vision.get("image_grid_thw", [])]
        actual = [end - begin for begin, end in image_bounds]
        if actual != expected:
            raise ValueError(f"Huanyu image token lengths {actual} != image grid lengths {expected}")
        video_bounds, start = [], None
        video_id = getattr(self, "video_token_id", _get(self.config, "video_token_id"))
        for index, token in enumerate(ids.tolist()):
            if token == video_id:
                start = index if start is None else start
            elif start is not None:
                video_bounds.append((start, index))
                start = None
        if start is not None:
            video_bounds.append((start, len(ids)))
        expected_video = [int(grid[1:].prod()) // self.spatial_merge_size ** 2
                          for grid in vision.get("video_grid_thw", []) for _ in range(int(grid[0]))]
        if [end - begin for begin, end in video_bounds] != expected_video:
            raise ValueError("Huanyu video token lengths do not match temporal-group grid lengths")
        return {
            "huanyu_audio_features": features,
            "huanyu_audio_lengths": lengths,
            "huanyu_audio_chunk_counts": torch.tensor([len(features)], dtype=torch.long),
            "huanyu_audio_bounds": torch.tensor(audio_bounds, dtype=torch.long).reshape(-1, 2),
            "image_bound": torch.tensor(image_bounds, dtype=torch.long).reshape(-1, 2),
        }

    def _scheme01_cached_inputs(self, input_ids, kwargs, bundle=None):
        """Bind native encoder outputs to the unmodified B800 placeholder IDs."""
        from . import engine_cache
        from .audio_alignment import find_audio_bounds

        request_key = kwargs["duplex_waveform_sha256"]
        spans = kwargs["scheme01_audio_spans"]
        if not spans:
            raise ValueError("B800 replay requires audio spans")
        placeholder = kwargs["scheme01_audio_placeholder_id"]
        counts = [end - begin for begin, end in spans]
        bounds = find_audio_bounds(torch.as_tensor(input_ids).reshape(-1), counts,
                                   start_token_id=self.audio_start_token_id, end_token_id=self.audio_end_token_id,
                                   placeholder_token_id=placeholder)
        left_pad = bounds[0][0] - spans[0][0]
        if left_pad < 0 or bounds != [(a + left_pad, b + left_pad) for a, b in spans]:
            raise ValueError("B800 audio positions changed between rollout and Actor processing")
        hidden = int(_get(_get(self.config, "text_config"), "hidden_size"))
        transport = kwargs.get("scheme01_input_transport", "file")
        if transport == "tq":
            if not isinstance(bundle, dict) or bundle.get("request_key") != request_key:
                raise ValueError("B800 TQ audio bundle missing or bound to a different request")
            shape = bundle.get("shape")
            if (not isinstance(shape, (list, tuple)) or any(type(dim) is not int for dim in shape)
                    or tuple(shape) != (len(spans), 12, hidden) or any(count != 12 for count in [s[1]-s[0] for s in spans])):
                raise ValueError(f"B800 TQ audio shape {shape!r} does not match the recorded spans and hidden size")
            raw = bundle.get("bf16")
            if not isinstance(raw, bytes) or len(raw) != len(spans) * 12 * hidden * 2:
                raise ValueError("B800 TQ payload length does not match its BF16 shape")
            import numpy as np
            words = np.frombuffer(raw, dtype="<u2").astype(np.uint16, copy=True)
            embeddings = torch.from_numpy(words).view(torch.bfloat16).reshape(tuple(shape))
            if not torch.isfinite(embeddings).all():
                raise ValueError("B800 TQ audio bundle contains NaN/Inf")
        elif transport == "file":
            if bundle is not None or not self.engine_embedding_cache:
                raise ValueError("B800 file transport requires the rollout embedding cache")
            embeddings = torch.stack([
                engine_cache.read_entry(self.engine_embedding_cache, engine_cache.unit_key(request_key, index),
                                        expected_tokens=count, hidden_size=hidden)
                for index, count in enumerate([s[1]-s[0] for s in spans])
            ])
        else:
            raise ValueError(f"Unknown B800 input transport {transport!r}")
        for index, (chunk, digest) in enumerate(zip(embeddings, kwargs["scheme01_embedding_digests"], strict=True)):
            if digest is not None:
                bits = chunk.contiguous().view(torch.uint16).numpy().astype("<u2", copy=False)
                if hashlib.sha256(bits).hexdigest() != digest:
                    raise ValueError(f"B800 unit {index}: cached embedding differs from native worker receipt")
        return {
            "huanyu_audio_lengths": torch.empty(0, dtype=torch.long),
            "huanyu_audio_chunk_counts": torch.tensor([len(embeddings)]),
            "huanyu_audio_bounds": torch.tensor(bounds, dtype=torch.long),
            "huanyu_cached_audio_embeds": embeddings,
            "huanyu_cached_image_counts": torch.tensor([0]),
            "huanyu_cached_video_counts": torch.tensor([0]),
            "huanyu_scheme01_audio_placeholder_id": torch.tensor([placeholder]),
            "huanyu_cache_enabled": torch.tensor([2]),
        }


    def build_multi_modal_inputs(self, input_ids, multi_modal_data, mm_processor_kwargs=None):
        data = multi_modal_data or {}
        kwargs = dict(mm_processor_kwargs or {})
        if "duplex_context_request_id" in kwargs:
            from .context_inputs import processor_inputs
            hidden = int(_get(_get(self.config, "text_config"), "hidden_size"))
            return processor_inputs(input_ids, data.get("duplex_context_audio"), kwargs, hidden)
        if "scheme01_audio_spans" in kwargs:
            return self._scheme01_cached_inputs(input_ids, kwargs, data.get("scheme01_audio_bundle"))
        vision = {**self._vision(data.get("images")), **self._video(data.get("videos"))}
        features, lengths, groups = self._audio(data.get("audios"), kwargs.get("sampling_rate", self.sampling_rate))
        inputs = {**vision, **self._bound_inputs(input_ids, features, lengths, groups, vision)}
        engine_ctx = None
        if self.engine_embedding_cache:
            waveform_sha = kwargs.get("duplex_waveform_sha256")
            if not isinstance(waveform_sha, str) or not waveform_sha:
                raise ValueError(
                    "Huanyu engine audio cache is enabled but the sample has no "
                    "duplex_waveform_sha256 (duplex_meta['audio_fingerprint']['sha256'] missing)"
                )
            engine_ctx = {
                "waveform_sha256": waveform_sha,
                "ref_audio_sha256": kwargs.get("duplex_ref_audio_sha256"),
            }
        self._use_embedding_cache(inputs, vision, features, lengths, groups=groups, engine_ctx=engine_ctx)
        return inputs

    def dedup_pad_tokens(self, prompt_ids):
        """The Huanyu rollout hook contracts spans using actual media metadata.

        A token-only contraction cannot distinguish two consecutive input audios
        from two chunks belonging to one audio. Refuse that ambiguity instead of
        guessing from adjacency or changing the number of media items.
        """
        ids = list(prompt_ids)
        if self.audio_start_token_id in ids or self.vision_start_token_id in ids:
            raise RuntimeError(
                "Huanyu rollout received expanded media tokens without metadata-aware "
                "contraction; install the Huanyu rollout_inputs hook before starting servers"
            )
        return ids


def _rope_token_types(processor, input_ids, attention_mask=None):
    """Describe the actual padded sequence for the newer Qwen RoPE API.

    Audio slots use ordinary sequential positions (type 0); their embeddings
    are replaced separately by the Huanyu forward bridge. Paired video groups
    use video_pad and video grids/type 2; still images retain type 1.
    """
    if not isinstance(input_ids, torch.Tensor) or input_ids.ndim != 2:
        raise ValueError("Huanyu RoPE requires input_ids with shape [batch, sequence]")
    token_types = torch.zeros_like(input_ids, dtype=torch.long)
    token_types.masked_fill_(input_ids == processor.image_token_id, 1)
    video_token_id = _get(processor.config, "video_token_id")
    if video_token_id is not None:
        token_types.masked_fill_(input_ids == int(video_token_id), 2)
    if attention_mask is not None:
        if attention_mask.shape != input_ids.shape:
            raise ValueError("Huanyu RoPE attention_mask must match input_ids [batch, sequence]")
        token_types.masked_fill_(~attention_mask.to(device=input_ids.device, dtype=torch.bool), 0)
    return token_types


def _bind_qwen_rope(processor):
    """Use the installed HF implementation rather than fabricate text positions."""
    module = importlib.import_module("transformers.models.qwen3_5_moe.modeling_qwen3_5_moe")
    owner = next((getattr(module, name, None) for name in
                  ("Qwen3_5MoeModel", "Qwen3_5MoeForConditionalGeneration")
                  if callable(getattr(getattr(module, name, None), "get_rope_index", None))), None)
    if owner is None:
        raise RuntimeError("Installed Qwen3.5-MoE model exposes no get_rope_index; cannot construct Huanyu multimodal positions")
    # Current HF versions factor vision-position construction into one helper.
    for name in ("get_vision_position_ids", "get_llm_pos_ids_for_vision"):
        method = getattr(owner, name, None)
        if method is not None:
            descriptor = inspect.getattr_static(owner, name)
            bound = method if isinstance(descriptor, (staticmethod, classmethod)) else types.MethodType(method, processor)
            setattr(processor, name, bound)
    native = owner.get_rope_index
    signature = inspect.signature(native)
    parameters = signature.parameters

    def get_rope_index(self, *args, **kwargs):
        supported = {key: value for key, value in kwargs.items() if key in parameters}
        bound = signature.bind_partial(self, *args, **supported)
        if "mm_token_type_ids" in parameters and bound.arguments.get("mm_token_type_ids") is None:
            bound.arguments["mm_token_type_ids"] = _rope_token_types(
                self, bound.arguments.get("input_ids"), bound.arguments.get("attention_mask")
            )
        positions, deltas = native(*bound.args, **bound.kwargs)
        return positions.long(), deltas

    processor.get_rope_index = types.MethodType(get_rope_index, processor)


def build_huanyu_processor(model_path, model_config, *, install_bridge=True, use_cache=None):
    from .runtime_imports import load_huanyu_native

    from transformers import AutoConfig, AutoTokenizer
    from transformers.models.qwen2_vl.image_processing_qwen2_vl import Qwen2VLImageProcessor

    trust = bool(_get(model_config, "trust_remote_code", False))
    config = AutoConfig.from_pretrained(model_path, trust_remote_code=trust)
    audio_config = _get(config, "audio_config", {})
    if _get(audio_config, "model_type") != "huanyu_conformer_0_6b":
        raise ValueError("Huanyu processor requires audio_config.model_type=huanyu_conformer_0_6b")
    path = Path(model_path) / "audio_preprocessor_config.json"
    if not path.is_file():
        raise FileNotFoundError(f"Huanyu training requires validated declarative audio frontend metadata: {path}")
    pre = json.loads(path.read_text(encoding="utf-8"))
    if pre.get("feature_type") != "fbank" or int(pre.get("feature_size", 0)) != int(_get(audio_config, "input_feat_per_channel", 0)):
        raise ValueError("Huanyu audio_preprocessor_config feature width must match audio_config.input_feat_per_channel")
    if int(pre.get("sampling_rate", 0)) != 16000:
        raise ValueError("This Huanyu integration requires the verified 16000 Hz frontend")
    if int(pre["feature_size"]) != 40:
        raise ValueError("This training bridge supports the verified 40-bin declarative Huanyu checkpoint only")
    if int(_get(audio_config, "projector_downsample_rate", 0)) != 2:
        raise ValueError("Huanyu processor requires verified VGG /4 and projector fold /2")
    runtime = load_huanyu_native()
    frontend = runtime.HuanyuFbankFeatureExtractor(
        feature_size=int(pre["feature_size"]), sampling_rate=int(pre["sampling_rate"]),
        n_fft=int(pre.get("n_fft", 400)), hop_length=int(pre.get("hop_length", 160)),
    )
    tokenizer = AutoTokenizer.from_pretrained(model_path, trust_remote_code=trust)
    image_processor = Qwen2VLImageProcessor.from_pretrained(model_path)
    processor = HuanyuProcessor(tokenizer, image_processor, frontend, config, pre)
    _bind_qwen_rope(processor)
    engine_cache_dir = os.environ.get("HUANYU_ENGINE_EMBED_CACHE_DIR", "").strip()
    if engine_cache_dir:
        processor.engine_embedding_cache = engine_cache_dir
        print(f"[huanyu-engine-cache] engine audio embedding reader: {engine_cache_dir}", flush=True)
    if use_cache is None:
        use_cache = os.environ.get("HUANYU_USE_PRECOMPUTE", "0") == "1"
    if use_cache:
        cache_dir = os.environ.get("HUANYU_EMBED_CACHE_DIR", "")
        if not cache_dir:
            if not engine_cache_dir and os.environ.get("B800_INPUT_TRANSPORT") != "tq":
                raise ValueError(
                    "HUANYU_USE_PRECOMPUTE=1 requires HUANYU_EMBED_CACHE_DIR "
                    "or HUANYU_ENGINE_EMBED_CACHE_DIR or B800_INPUT_TRANSPORT=tq"
                )
            # 引擎缓存模式：音频 embedding 来自 rollout，不需要预计算缓存对象。
        else:
            from .cache import HuanyuEmbeddingCache, make_cache_contract

            if os.environ.get("MINICPMO_TUNE_VISION", "0") == "1" or os.environ.get("MINICPMO_TUNE_AUDIO", "0") == "1":
                raise ValueError("Huanyu precompute requires frozen vision and audio")
            processor.embedding_cache = HuanyuEmbeddingCache(cache_dir, make_cache_contract(model_path, processor))
            print(f"[huanyu-cache] strict audio+vision cache reader: {cache_dir}", flush=True)
    if install_bridge:
        install_agent_loop_bridge()
    return processor


def install_agent_loop_bridge():
    """Patch only Huanyu instances; all other processors call their old method."""
    candidates = []
    for module_name, class_name in (
        ("verl.experimental.agent_loop.agent_loop", "AgentLoopWorker"),
        ("verl.trainer.ppo.v1.agent_loop_tq", "AgentLoopWorkerTQ"),
    ):
        module = importlib.import_module(module_name)
        cls = getattr(module, class_name)
        candidates.append(cls)
        modified = getattr(getattr(cls, "__ray_metadata__", None), "modified_class", None)
        if modified is not None:
            candidates.append(modified)
    installed = 0
    for cls in dict.fromkeys(candidates):
        original = getattr(cls, "_compute_multi_modal_inputs", None)
        if original is None:
            continue
        if getattr(original, "_huanyu_bridge", False):
            installed += 1
            continue

        def build(self, output, input_ids, _original=original):
            if not isinstance(getattr(self, "processor", None), HuanyuProcessor):
                return _original(self, output, input_ids)
            return self.processor.build_multi_modal_inputs(
                input_ids, output.multi_modal_data, getattr(output, "mm_processor_kwargs", None)
            )

        build._huanyu_bridge = True
        setattr(cls, "_compute_multi_modal_inputs", build)
        installed += 1
    if not installed:
        raise RuntimeError("No AgentLoopWorker multimodal-input method could be wired for Huanyu")


def load_huanyu_processor(model_path: str, *, trust_remote_code: bool):
    from transformers import AutoProcessor

    try:
        processor = AutoProcessor.from_pretrained(
            model_path, trust_remote_code=trust_remote_code
        )
    except Exception as exc:
        raise RuntimeError(
            f"Cannot load Huanyu processor from {model_path}: "
            f"{type(exc).__name__}: {exc}. Check processing_huanyu.py and its "
            "dependencies; if it reads mel_filter_path, that file must exist "
            "on each worker. No Whisper/tokenizer-only fallback was applied."
        ) from exc
    if not any(base.__name__ == "HuanyuMiniCPMOProcessor" for base in type(processor).__mro__):
        raise TypeError(
            f"Expected checkpoint HuanyuMiniCPMOProcessor, got "
            f"{type(processor).__module__}.{type(processor).__name__}"
        )
    if not callable(processor) or getattr(processor, "tokenizer", None) is None:
        raise TypeError("Huanyu processor must be callable and expose its tokenizer")
    return processor
