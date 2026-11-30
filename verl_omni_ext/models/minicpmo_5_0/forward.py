# Copyright 2026 Bytedance Ltd. and/or its affiliates
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""Adapt verl keyword inputs to the MiniCPM-O data-dictionary forward.

The multimodal path keeps media bounds aligned with each sample. Packed inputs
require explicit sequence boundaries and canvas positions; their GDN layers
are isolated per sequence. Attention masks are forwarded to the language model.
Precomputed embeddings are injected only when explicitly enabled.
"""

import logging
import os

import torch


logger = logging.getLogger(__name__)

_FORWARD_FLAG = "_verl_omni_minicpmo_forward_adapter"

# Marks the module as already having the vision position-embedding device hook
# installed, so repeated calls to build_minicpmo_forward_adapter don't
# double-register it.
_DEVICE_HOOK_FLAG = "_verl_omni_minicpmo_vision_pos_emb_device_hook"

# Marks the module as already having the audio encoder FSDP unshard hook
# installed, so repeated calls to build_minicpmo_forward_adapter don't
# double-register it.
_AUDIO_UNSHARD_FLAG = "_verl_omni_minicpmo_audio_fsdp_unshard_hook"

# Candidate attribute names for the LLM backbone inside MiniCPMO, most likely
# first.  V0-6 confirmed ``llm`` on the released checkpoint --
# ``self.llm = AutoModelForCausalLM.from_config(text_config)`` in
# ``MiniCPMO.__init__`` -- so it is an ``AutoModelForCausalLM``, which already
# returns an object carrying ``.logits``.  The rest are defensive.
_LLM_ATTR_CANDIDATES = ("llm", "language_model", "model", "thinker")

# Candidate attribute names for the vision tower inside MiniCPM-o.  V0-6
# measured ``self.vpm`` on this checkpoint -- ``MiniCPMO.__init__`` does
# ``self.vpm = MiniCPMVision(...)``.  The rest are defensive.
_VPM_ATTR_CANDIDATES = ("vpm", "vision_tower", "vision_model", "vision")

# Candidate attribute names for the audio encoder inside MiniCPM-o.  The
# checkpoint's ``MiniCPMO.__init__`` does ``self.apm = WhisperEncoder(...)``
# (the audio projection module).  The rest are defensive.
_APM_ATTR_CANDIDATES = ("apm", "audio_encoder", "audio_model", "audio_tower")

# Keys verl puts in model_inputs that are *not* multimodal payload.  Anything
# else arriving alongside them came from multi_modal_inputs.
_CORE_KEYS = frozenset({"input_ids", "attention_mask", "position_ids", "inputs_embeds"})

# Kwargs verl adds that the LLM backbone understands directly.
_PASSTHROUGH_KEYS = frozenset({"use_cache", "cu_seqlens", "cu_seqlens_cpu", "return_dict"})

# `data` keys the remote code reads with data[...] -- absent means KeyError.
# Measured by V0-6; see the module docstring.
_DATA_REQUIRED_KEYS = ("input_ids", "image_bound", "audio_bounds", "position_ids")

# Of those, the ones that must carry a real tensor.  The other two are modality
# bounds, and upstream satisfies them with a sentinel when the modality is
# absent (dataloader.py:287 / :292), so this adapter does the same.
_DATA_REQUIRED_TENSOR_KEYS = ("input_ids", "position_ids")

# Upstream's "this packed row has no image/audio" value.  Note the shape: an
# outer per-sample list (length B) whose entry is an empty list, *not* None and
# *not* an empty outer list -- ``get_vllm_embedding`` indexes ``[i]`` per sample.
_MODALITY_BOUND_KEYS = ("image_bound", "audio_bounds")

# `data` keys the remote code reads with data.get(...) -- safe to omit.
_DATA_OPTIONAL_KEYS = ("attention_mask", "tgt_sizes", "audio_features")

# Escape hatch for the packed-multimodal refusal. Deliberately a *different*
# variable from MINICPMO_ENABLE_MM_FORWARD, because they gate different risks:
# that one gates "unvalidated", this one gates "measured to be wrong".
_PACKED_MM_OVERRIDE = "MINICPMO_ALLOW_PACKED_MM_FORWARD"

# Bookkeeping keys MiniCPM* processors emit that the LLM forward does not
# accept. verl_mm drops this one explicitly, with the comment "MiniCPMV model
# forward does not consume image_sizes; leaving it will be passed through to
# the LLM and can error" (verl/utils/model.py:738-740,
# verl/utils/dataset/vision_utils.py:139-140).
_MM_DROP_KEYS = ("image_sizes",)


def _empty_bound_sentinel(batch_size):
    """Upstream's empty-modality value: one empty list per sample.

    ``dataloader.py:285-292`` writes ``[torch.vstack(bounds)]`` when the packed
    row carries images and ``[[]]`` when it does not -- always the key, never
    ``None``.  Upstream always packs to ``B=1``; verl may not, so this scales
    with the batch instead of hard-coding ``[[]]``.
    """
    return [[] for _ in range(max(int(batch_size), 1))]


def _pad_and_concat_audio_features(value):
    """Collapse a per-sample list of ``[n_chunks, mel, T]`` into one padded 3-D tensor.

    ``get_audio_embedding`` reads ``batch_size, _, max_mel_seq_len =
    wavforms.shape`` and then builds its attention mask from ``max_mel_seq_len``,
    so it needs a single tensor whose first dimension counts audio chunks across
    the whole batch.  What arrives instead is a Python list -- one entry per
    sample -- because ``extract_multi_modal_inputs`` skips ``torch.cat`` on the
    ``has_image_bound`` branch.

    Each sample's entry is already padded across *its own* chunks by
    ``audio_feature_extract``, but two samples' padding lengths need not agree,
    so a bare ``torch.cat`` on the time axis would raise.  Pad to the batch-wide
    maximum first, then concatenate.  Zero padding is what the processor itself
    pads with, and ``audio_feature_lens`` carries the true lengths, so the
    padding is masked out downstream rather than read as signal.

    A tensor that is already 3-D passes through untouched.
    """
    import torch

    if isinstance(value, torch.Tensor):
        return value

    parts = [v for v in value if v is not None and len(v)]
    if not parts:
        return value

    parts = [v if v.dim() == 3 else v.unsqueeze(0) for v in parts]
    max_len = max(v.shape[-1] for v in parts)
    padded = [
        v if v.shape[-1] == max_len else torch.nn.functional.pad(v, (0, max_len - v.shape[-1]))
        for v in parts
    ]
    return torch.cat(padded, dim=0)


def _concat_audio_feature_lens(value):
    """Flatten the per-sample audio lengths into one 1-D tensor.

    Must stay in step with ``_pad_and_concat_audio_features``: the model pairs
    each row of the concatenated features with one entry here, so a per-sample
    list would misalign every chunk after the first sample's.

    Returns a **list of 1-D tensors**, not a single 1-D tensor. The remote
    ``get_audio_embedding`` calls ``torch.hstack(audio_feature_lens_raw)``,
    which requires a sequence of tensors -- a single tensor raises
    ``TypeError: hstack(): argument 'tensors' must be tuple of Tensors, not
    Tensor``. The vllm_omni fork handles a tensor input by ``unbind(0)``
    first, but the checkpoint's HF-cached copy does not, so the adapter must
    hand back a list. Each entry is flattened so a per-sample ``(1, n_chunks)``
    shape becomes ``(n_chunks,)`` -- what hstack expects from each piece.
    """
    import torch

    if isinstance(value, torch.Tensor):
        return [value.flatten()]

    parts = [torch.as_tensor(v).flatten() for v in value if v is not None and len(v)]
    if not parts:
        return value

    return parts



def _is_empty_payload(value):
    """True if *value* carries no actual modality data.

    The distinction this function draws is the whole reason it exists.  verl's
    ``_compute_multi_modal_inputs`` (agent_loop.py:880-892) calls
    ``build_multimodal_processor_inputs`` **unconditionally** whenever a
    processor exists -- with ``images=None, videos=None, audio=None`` for a
    text-only row.  Qwen2.5-VL's processor answers that call by omitting
    ``pixel_values`` entirely, so upstream's presence-based reasoning ("this key
    is here, therefore there is an image") happens to hold.  MiniCPM-o's
    processor answers it by emitting the *full* key set with empty containers,
    per the ``[[]]`` sentinel convention documented in this module's docstring.

    So on this checkpoint a text-only gsm8k batch arrives wearing
    ``pixel_values``, ``image_bound``, ``audio_features`` and five more.
    Presence means nothing here; only content does.

    Conservative by construction: anything this function does not recognise is
    reported as *non*-empty, so an unrecognised payload takes the refusal path
    rather than being silently waved through to the text bypass.
    """
    if value is None:
        return True
    numel = getattr(value, "numel", None)
    if callable(numel):  # torch.Tensor
        try:
            return numel() == 0
        except Exception:
            return False
    shape = getattr(value, "shape", None)
    if shape is not None:  # numpy and friends; () stays non-empty
        try:
            return 0 in tuple(shape)
        except TypeError:
            return False
    if isinstance(value, (list, tuple)):
        # all(()) is True, so both [] and the [[]] sentinel report empty.
        return all(_is_empty_payload(v) for v in value)
    if isinstance(value, dict):
        return all(_is_empty_payload(v) for v in value.values())
    return False


def _position_embedding_device_hook(module, args, kwargs):
    """forward_pre_hook: move position-embedding indices onto the weight's device.

    The checkpoint's remote ``SiglipVisionEmbeddings.forward`` computes
    ``pos_ids`` on CPU (``torch.arange`` / ``torch.bucketize`` inside
    ``_create_position_ids``) and feeds them straight to
    ``self.position_embedding(pos_ids)``.  After FSDP shard-up the embedding
    weight sits on NPU:0, so ``nn.Embedding`` raises
    ``Expected all tensors to be on the same device, but got indices is on cpu``.

    The vllm_omni fork fixes this with ``.to(weight.device)`` at the end of
    ``_create_position_ids``; the HF-cached copy this checkpoint ships does
    not.  Rather than edit the cached remote file, this hook moves the input
    onto the weight's device before the lookup runs.
    """
    weight_device = module.weight.device
    moved = False
    new_args = list(args)
    if new_args and isinstance(new_args[0], torch.Tensor) and new_args[0].device != weight_device:
        new_args[0] = new_args[0].to(weight_device)
        moved = True
    for _k in ("input", "indices"):
        _v = kwargs.get(_k)
        if isinstance(_v, torch.Tensor) and _v.device != weight_device:
            kwargs[_k] = _v.to(weight_device)
            moved = True
    if moved:
        return tuple(new_args), kwargs
    return None


def patch_vision_position_embedding_device(module):
    """Install the device-fix hook on the vision tower's position embeddings.

    Idempotent: re-applying to an already-patched module is a no-op (the
    ``_DEVICE_HOOK_FLAG`` attribute guards against double-registration).

    Scoped to ``nn.Embedding`` submodules whose dotted name contains
    "position", so the LLM backbone's ``embed_tokens`` is untouched.
    """
    if getattr(module, _DEVICE_HOOK_FLAG, False):
        return
    vpm = None
    for name in _VPM_ATTR_CANDIDATES:
        sub = getattr(module, name, None)
        if sub is not None and hasattr(sub, "forward"):
            vpm = sub
            break
    if vpm is None:
        # print, not logger: muted on the vLLM-driver ranks (see the note in
        # patch_audio_encoder_fsdp_unshard). A silently skipped patch is how
        # log 18 lost three hours to a device mismatch.
        print(
            "[verl-omni] MiniCPM-o vision tower not found under "
            f"{_VPM_ATTR_CANDIDATES}; skipping position-embedding device patch. "
            "If training fails with 'indices is on cpu, different from other "
            "tensors on npu', this is why.",
            flush=True,
        )
        return

    patched = []
    for child_name, child in vpm.named_modules():
        if isinstance(child, torch.nn.Embedding) and "position" in child_name:
            child.register_forward_pre_hook(_position_embedding_device_hook, with_kwargs=True)
            patched.append(child_name)
    if patched:
        setattr(module, _DEVICE_HOOK_FLAG, True)
        print(
            "[verl-omni] MiniCPM-o vision position-embedding device patch "
            f"installed on: {patched}",
            flush=True,
        )
    else:
        print(
            "[verl-omni] No position_embedding nn.Embedding found on the vision "
            f"tower ({type(vpm).__name__}); skipping device patch. If training "
            "fails with 'indices is on cpu', this is why.",
            flush=True,
        )


def _apm_unshard_pre_hook(module, args):
    """forward_pre_hook: unshard all FSDP2-wrapped nn.Embedding children on the
    audio encoder before its forward runs.

    The problem: verl's ``_select_fsdp2_wrap_targets`` (fsdp_utils.py:554)
    wraps EVERY ``nn.Embedding`` individually with ``fully_shard``.  That
    includes the Whisper audio encoder's position embedding.  When the
    Whisper forward reads ``self.embeddings.position_embedding.weight``
    directly (instead of calling it through ``__call__``), the FSDP2
    all-gather hook never fires, and ``.weight`` is still a DTensor.  Adding
    it to ``inputs_embeds`` (a plain tensor) raises::

        RuntimeError: aten.add.Tensor got mixed torch.Tensor and DTensor

    The vision tower does not hit this because its forward calls
    ``self.position_embedding(pos_ids)`` via ``__call__``, which triggers the
    FSDP2 all-gather.  The audio encoder reads ``.weight`` directly, so we
    must unshard proactively here.

    This hook iterates over the audio encoder's submodules, finds FSDP2-wrapped
    ones (detected by having a callable ``unshard`` method, which only
    ``FSDPModule`` instances expose), and calls ``unshard()`` on each.  The
    reshard happens automatically when the parent FSDP unit's post-forward
    hook fires.
    """
    # Sorted by dotted name so every rank walks the same modules in the same
    # order.  The module tree is structurally identical across ranks, so this
    # makes the *sequence* of unshard() calls rank-invariant.  named_modules()
    # is already deterministic in practice; sorting removes the assumption,
    # which matters because each unshard() is an all-gather.
    targets = sorted(
        (
            (_name, child)
            for _name, child in module.named_modules()
            if callable(getattr(child, "unshard", None))
        ),
        key=lambda name_child: name_child[0],
    )

    failed = []
    for name, child in targets:
        try:
            child.unshard()
        except Exception as exc:
            failed.append(f"{name}: {type(exc).__name__}: {exc}")
    if failed:
        logger.warning("Audio encoder unshard failed: %s", failed)


def patch_audio_encoder_fsdp_unshard(module):
    """Install the FSDP unshard hook on the audio encoder.

    Idempotent: re-applying to an already-patched module is a no-op (the
    ``_AUDIO_UNSHARD_FLAG`` attribute guards against double-registration).
    """
    if getattr(module, _AUDIO_UNSHARD_FLAG, False):
        return
    apm = None
    for name in _APM_ATTR_CANDIDATES:
        sub = getattr(module, name, None)
        if sub is not None and hasattr(sub, "forward"):
            apm = sub
            break
    if apm is None:
        # print, not logger: Ray workers suppress logger.warning (proven
        # multiple times in earlier logs). This diagnostic must survive.
        print(
            "[verl-omni] MiniCPM-o audio encoder not found under "
            f"{_APM_ATTR_CANDIDATES}; skipping FSDP unshard patch. "
            "If training fails with 'mixed torch.Tensor and DTensor' in "
            "the audio encoder, this is why.",
            flush=True,
        )
        return

    apm.register_forward_pre_hook(_apm_unshard_pre_hook)
    setattr(module, _AUDIO_UNSHARD_FLAG, True)



def find_llm_backbone(module):
    """Return ``(attr_name, submodule)`` for MiniCPM-o's LLM backbone.

    The candidate list is ordered, so this is a *guess* -- and pitfall 33 (V0-9
    resolved Whisper instead of the LLM and produced a syntactically fine,
    entirely wrong analysis) says every guess must be followed by a check that
    what came back is what was wanted.  Here that check is ``lm_head``: the
    caller is about to read ``.logits`` off this submodule's output, which only
    a CausalLM produces.  A vision or audio tower would sail through the
    ``hasattr(sub, "forward")`` test and fail much later with a shape error.

    The expected resolution on this checkpoint is
    ``llm -> Qwen3_5MoeForCausalLM``: ``MiniCPMO.__init__`` does
    ``self.llm = AutoModelForCausalLM.from_config(text_config)``, and the
    hf2mcore converter's parameter tree confirms the sub-keys
    (``llm.model.embed_tokens.weight`` / ``llm.model.norm.weight`` /
    ``llm.lm_head.weight`` / ``llm.mtp.*``).

    Raises:
        AttributeError: if no candidate attribute is present, or none of the
            present ones looks like a CausalLM -- listing what the module
            actually exposes so the caller can extend ``_LLM_ATTR_CANDIDATES``.
    """
    rejected = []
    for name in _LLM_ATTR_CANDIDATES:
        sub = getattr(module, name, None)
        if sub is None or not hasattr(sub, "forward"):
            continue
        if not (hasattr(sub, "lm_head") or hasattr(sub, "get_output_embeddings")):
            # Present, callable, but headless -- a tower, not the backbone.
            rejected.append(f"{name}({type(sub).__name__}, no lm_head)")
            continue
        logger.info(
            "MiniCPM-o LLM backbone resolved: module.%s -> %s%s",
            name,
            type(sub).__name__,
            f" (rejected earlier candidates: {', '.join(rejected)})" if rejected else "",
        )
        return name, sub

    available = sorted(n for n, _ in module.named_children())
    raise AttributeError(
        f"Could not find the LLM backbone on {type(module).__name__}. Tried "
        f"{_LLM_ATTR_CANDIDATES}"
        + (f"; rejected {rejected} for having no lm_head" if rejected else "")
        + f"; the module exposes {available}. Add the right name to "
        "_LLM_ATTR_CANDIDATES in verl_omni/models/transformers/minicpmo_5_0_forward.py, "
        "or relax the lm_head check if this checkpoint keeps the head outside the backbone."
    )


def build_minicpmo_forward_adapter(module):
    """Give *module* a verl-shaped keyword ``forward``. Returns the module.

    Idempotent: re-applying to an already-adapted module is a no-op.

    The adapter is bound to the **instance**, not the class, matching the
    Qwen3-Omni precedent.  Binding to the class would leak across every
    MiniCPMO instance in the process, including the rollout engine's.
    """
    if getattr(module, _FORWARD_FLAG, False):
        return module

    llm_attr, llm = find_llm_backbone(module)
    original_forward = module.forward
    allow_mm = os.environ.get("MINICPMO_ENABLE_MM_FORWARD", "0") == "1"

    # The vision tower's position_embedding weight is on NPU after model load,
    # but the HF-cached SiglipVisionEmbeddings.forward computes pos_ids on CPU
    # and feeds them straight to nn.Embedding without a .to(weight.device). The
    # vllm_omni fork has that .to(); the checkpoint's remote code does not.
    # Install a forward pre-hook to bridge the gap -- see
    # patch_vision_position_embedding_device for the rationale.
    patch_vision_position_embedding_device(module)

    # The audio encoder's nn.Embedding submodules are individually FSDP2-wrapped
    # by verl's _select_fsdp2_wrap_targets (it wraps ALL nn.Embedding). The
    # Whisper forward reads position_embedding.weight directly (not via __call__),
    # so the FSDP2 all-gather never fires and .weight stays a DTensor. Install a
    # forward pre-hook on the audio encoder to unshard FSDP-wrapped children
    # before the forward runs. See patch_audio_encoder_fsdp_unshard.
    #
    # Always install unshard hook, even when precompute cache is active:
    # compute_log_prob / ref_log_prob paths re-forward the rollout's input_ids
    # WITHOUT precomputed embeds (NonTensorData only travels through
    # _compute_multi_modal_inputs in the rollout path). When cache miss
    # occurs in these paths, Whisper forward runs and needs the unshard hook
    # to avoid DTensor mismatch (aten.add.Tensor got mixed Tensor+DTensor).
    _precompute_cache_dir = os.environ.get("MINICPMO_EMBED_CACHE_DIR", "")
    patch_audio_encoder_fsdp_unshard(module)

    # Precomputed embedding injection: freeze the encoders and patch
    # get_audio_embedding to use cached embeddings. This bypasses Whisper + ViT
    # during forward, eliminating the multimodal load imbalance that causes
    # FSDP2 per-layer AllGather timeout. See precompute.py for the offline
    # cache generation script.
    #

    _precompute_on = os.environ.get("MINICPMO_USE_PRECOMPUTE", "0") == "1"
    _packed_mm_on = os.environ.get(_PACKED_MM_OVERRIDE, "0") == "1"
    if _packed_mm_on:
        if _precompute_on:
            raise RuntimeError("Packed MiniCPM-O multimodal forward requires precompute to be disabled")
        from .packed_mm import install_packed_gdn, install_packed_position_override
        install_packed_position_override(module)
        _gdn_layers = install_packed_gdn(llm)
        logger.info("Installed packed GDN handling on %d layers", _gdn_layers)
    if _precompute_on:
        if not _precompute_cache_dir:
            raise RuntimeError(
                "MINICPMO_USE_PRECOMPUTE=1 但没有给 MINICPMO_EMBED_CACHE_DIR —— "
                "不知道去哪个目录读缓存。要么把 cache 目录补上，要么把 "
                "MINICPMO_USE_PRECOMPUTE 置 0（默认）走实时前向。"
            )
        if not os.path.isdir(_precompute_cache_dir):
            raise RuntimeError(
                f"MINICPMO_USE_PRECOMPUTE=1 但缓存目录不存在：{_precompute_cache_dir!r}。"
                " 这种配置下每一行都会 cache miss，而 miss 的兜底是**静默全零 embedding**，"
                "训练会照跑、loss 照降、数值全错。要么先生成缓存，要么把 "
                "MINICPMO_USE_PRECOMPUTE 置 0（默认）。"
            )
        from .precompute import patch_precomputed_embeddings
        patch_precomputed_embeddings(module, _precompute_cache_dir)

    def _forward(input_ids=None, attention_mask=None, position_ids=None,
                 cu_seqlens=None, cu_seqlens_cpu=None, **kwargs):
        if cu_seqlens is not None:
            kwargs["cu_seqlens"] = cu_seqlens
        if cu_seqlens_cpu is not None:
            kwargs["cu_seqlens_cpu"] = cu_seqlens_cpu
        mm_keys = sorted(k for k in kwargs if k not in _CORE_KEYS and k not in _PASSTHROUGH_KEYS)
        # Route on payload, not on presence -- see _is_empty_payload. The two
        # lists differ exactly when the processor emitted its empty sentinels
        # for a text-only row, which on this checkpoint is every V1-V3 batch.
        mm_payload_keys = [k for k in mm_keys if not _is_empty_payload(kwargs[k])]
        empty_mm_keys = [k for k in mm_keys if k not in mm_payload_keys]

        if not mm_payload_keys and not allow_mm:
            # Text-only: straight to the LLM backbone, which already speaks
            # verl's calling convention and returns .logits.
            #
            # Strictly, the data-dict path could now take a text-only batch too
            # -- the empty-modality sentinel below is exactly what upstream
            # feeds it for an image-free row. The bypass is still the right
            # default, for a reason that has nothing to do with convenience:
            # going through MiniCPMO.forward means going through
            # _compute_position_ids, and under canvas mrope_mode that
            # substitutes self-computed positions for verl's. For a packed
            # text batch verl's positions are known-correct (they restart per
            # sequence), so the bypass is the path that preserves them. It is
            # also, byte for byte, the path the validated Qwen3.5-MoE GSPO run
            # exercises.
            #
            # kwargs may still hold the processor's empty sentinels here; they
            # are dropped rather than forwarded, because the backbone is a stock
            # CausalLM that has never heard of image_bound.
            passthrough = {k: v for k, v in kwargs.items() if k in _PASSTHROUGH_KEYS}
            return llm(
                input_ids=input_ids,
                attention_mask=attention_mask,
                position_ids=position_ids,
                **passthrough,
            )

        if not allow_mm:
            raise NotImplementedError(
                "MiniCPM-O multimodal input requires MINICPMO_ENABLE_MM_FORWARD=1 "
                f"(received {mm_payload_keys})."
            )

        if attention_mask is None and not _packed_mm_on:
            raise NotImplementedError(
                "Packed MiniCPM-O multimodal forward is disabled. Use remove_padding=False, "
                f"or explicitly enable the experimental boundary-safe path with {_PACKED_MM_OVERRIDE}=1."
            )

        # Repack into the single `data` dict the remote code expects, in the
        # shape ModelBest's own collator produces (dataloader.py:268-295).
        data = {"input_ids": input_ids, "attention_mask": attention_mask, "position_ids": position_ids}
        for k in mm_keys:
            if k in _MM_DROP_KEYS:
                continue
            data[k] = kwargs[k]

        if attention_mask is None:
            if cu_seqlens is None:
                raise ValueError("Packed MiniCPM-O multimodal forward requires cu_seqlens")
            if getattr(module.config, "mrope_mode", None) != "canvas":
                raise ValueError("Packed MiniCPM-O multimodal forward requires canvas M-RoPE")
            from .packed_mm import repack_media
            data = repack_media(module, data, cu_seqlens_cpu if cu_seqlens_cpu is not None else cu_seqlens)

        # audio_features is the one key the per-sample-list collation gets wrong.
        #
        # extract_multi_modal_inputs takes its has_image_bound branch as soon as
        # any sample carries image_bound, and that branch keeps every value as a
        # per-sample list with no torch.cat. For pixel_values / image_bound /
        # tgt_sizes that is exactly right -- get_vllm_embedding indexes them
        # with [i]. For audio it is not: get_audio_embedding opens with
        #
        #     batch_size, _, max_mel_seq_len = wavforms.shape
        #
        # i.e. it wants ONE padded 3-D tensor, and a list has no .shape.
        # Samples also disagree on the mel time axis, so they cannot simply be
        # concatenated -- they have to be padded to a common length first.
        if data.get("audio_features") is not None:
            data["audio_features"] = _pad_and_concat_audio_features(data["audio_features"])
        if data.get("audio_feature_lens") is not None:
            data["audio_feature_lens"] = _concat_audio_feature_lens(data["audio_feature_lens"])

        # verl's training stack only moves input_ids / attention_mask /
        # position_ids to the NPU; the extra mm kwargs stay on CPU.
        # pixel_values / image_bound / tgt_sizes are per-sample lists of tensors
        # (get_vllm_embedding indexes them with [i]); audio_features is a single
        # padded 3-D tensor after the reshape above; audio_feature_lens is a
        # list of 1-D tensors (one per sample) because the remote code calls
        # torch.hstack on it.
        if input_ids is not None and input_ids.device.type != "cpu":
            _dev = input_ids.device
            for _k, _v in list(data.items()):
                if isinstance(_v, torch.Tensor):
                    data[_k] = _v.to(_dev)
                elif isinstance(_v, list) and _v and isinstance(_v[0], torch.Tensor):
                    data[_k] = [_t.to(_dev) for _t in _v]

        if data.get("pixel_values") is None:
            data["pixel_values"] = []
        if data.get("tgt_sizes") is None:
            data["tgt_sizes"] = []

        missing = [k for k in _DATA_REQUIRED_TENSOR_KEYS if data.get(k) is None]
        if missing:
            raise NotImplementedError(
                f"MiniCPM-o's data-dict forward requires {missing}, which this batch does not "
                "carry. The remote code reads these with data[...] (not .get), so they are "
                "mandatory. The dataset's multi_modal_inputs must supply them -- see "
                "implementation plan section 4.6 (data.custom_cls) and section 4.7."
            )

        # image_bound / audio_bounds are read with data[...] too, but upstream
        # never omits them: a packed row with no image gets [[]] rather than a
        # missing key (dataloader.py:287, :292). Synthesising the same sentinel
        # is what lets a mixed batch -- some samples with images, some without --
        # go through one code path instead of two.
        batch_size = getattr(input_ids, "shape", (1,))[0] if input_ids is not None else 1
        for k in _MODALITY_BOUND_KEYS:
            if data.get(k) is None:
                data[k] = _empty_bound_sentinel(batch_size)

        passthrough = {k: v for k, v in kwargs.items() if k in _PASSTHROUGH_KEYS}

        # Inject precomputed embeddings if cache is enabled. This sets
        # data["_precomputed_audio_embeds"] (consumed by patched
        # get_audio_embedding) and data["vision_hidden_states"] (consumed by
        # the existing check in get_vision_embedding). On cache miss, raises
        # RuntimeError (no silent fallback — see _inject_precomputed_embeddings).
        if _precompute_on and _precompute_cache_dir:
            from .precompute import _inject_precomputed_embeddings
            _inject_precomputed_embeddings(data, _precompute_cache_dir)

        # The checkpoint uses the mask for positions but passes only kwargs to
        # its language model, so forward the mask there as well.
        return original_forward(data=data, attention_mask=attention_mask, **passthrough)

    module.forward = _forward
    setattr(module, _FORWARD_FLAG, True)
    logger.info(
        "Installed MiniCPM-o forward adapter: verl keyword calls now route to `%s` "
        "(text-only) or the original data-dict forward (multimodal, gated).",
        llm_attr,
    )
    return module
