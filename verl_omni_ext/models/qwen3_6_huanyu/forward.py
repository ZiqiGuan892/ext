"""Insert Huanyu audio features while retaining the HF image/text forward.

The initial integration uses padded [B,S] inputs. Audio is encoded by the
installed vLLM-Omni implementation, then replaces only verified audio slots in
the token-embedding result. Keeping input_ids in the original HF forward also
keeps its image/video masks and mRoPE construction intact.
"""

from contextvars import ContextVar
from functools import wraps
from numbers import Integral
import os
from types import MethodType

import torch
from torch.nn import functional as F

from .audio_alignment import find_audio_bounds, insert_audio_embeddings
from .aqa_position_ids import restore_huanyu_aqa_positions


_ACTIVE_AUDIO = ContextVar("huanyu_training_audio", default=None)
_FLAG = "_verl_huanyu_forward_installed"


def _unwrap(value):
    if type(value).__name__ in ("NonTensorData", "NonTensorStack"):
        return value.data if hasattr(value, "data") else value.tolist()
    return value


def _feature_chunks(value):
    value = _unwrap(value)
    if value is None:
        return []
    if isinstance(value, torch.Tensor):
        if value.numel() == 0:
            return []
        if value.ndim == 2:
            return [value]
        if value.ndim in (3, 4):
            return [chunk for item in value for chunk in _feature_chunks(item)]
        raise ValueError("Huanyu audio features must be [F,T] chunks or a batch of chunks")
    if isinstance(value, (list, tuple)):
        return [chunk for item in value for chunk in _feature_chunks(item)]
    raise TypeError(f"Unsupported Huanyu audio feature container: {type(value).__name__}")


def _lengths(value):
    value = _unwrap(value)
    if value is None:
        return []
    if isinstance(value, torch.Tensor):
        if value.dtype == torch.bool or value.is_floating_point() or value.is_complex():
            raise TypeError("Huanyu audio lengths must be integers")
        return [int(item) for item in value.reshape(-1).tolist()]
    if isinstance(value, Integral) and not isinstance(value, bool):
        return [int(value)]
    if isinstance(value, (list, tuple)):
        return [length for item in value for length in _lengths(item)]
    raise TypeError("Huanyu audio lengths must contain integers")


def _flatten_visual(value, name):
    value = _unwrap(value)
    if isinstance(value, torch.Tensor):
        return value
    if isinstance(value, (list, tuple)):
        tensors = [_flatten_visual(item, name) for item in value]
        tensors = [item for item in tensors if item is not None and item.numel()]
        return torch.cat(tensors, dim=0) if tensors else None
    if value is None:
        return None
    raise TypeError(f"Unsupported {name} container: {type(value).__name__}")


def _prepare_features(features, lengths):
    chunks = _feature_chunks(features)
    lens = _lengths(lengths)
    if len(chunks) != len(lens):
        raise ValueError(f"Huanyu audio chunk count {len(chunks)} != length count {len(lens)}")
    if not chunks:
        return None, None
    width = chunks[0].shape[0]
    for chunk, length in zip(chunks, lens):
        if chunk.shape[0] != width or not chunk.is_floating_point():
            raise ValueError("Huanyu audio chunks must share a floating-point feature dimension")
        if not 0 < length <= chunk.shape[-1]:
            raise ValueError(f"Invalid Huanyu audio frame length {length} for shape {tuple(chunk.shape)}")
    max_length = max(lens)
    max_length += -max_length % 4
    batch = torch.stack([F.pad(chunk[:, :length], (0, max_length - length))
                         for chunk, length in zip(chunks, lens)])
    return batch, torch.tensor(lens, dtype=torch.long, device=batch.device)


def _image_spans(row, image_token_id):
    spans, start = [], None
    for i, token in enumerate(row.tolist()):
        if token == image_token_id:
            start = i if start is None else start
        elif start is not None:
            spans.append((start, i))
            start = None
    if start is not None:
        spans.append((start, len(row)))
    return spans


def _cached_video_spans(row, chunks, grids, video_token_id, spatial_merge_size):
    """Split each video's tokens over its temporal spans, preserving timestamps."""
    bounds = _image_spans(row, video_token_id) if video_token_id is not None else []
    if len(bounds) != sum(int(grid[0]) for grid in grids):
        raise ValueError("Huanyu cached video spans do not match per-sample temporal grids")
    pieces, cursor = [], 0
    for chunk, grid in zip(chunks, grids, strict=True):
        temporal, height, width = (int(value) for value in grid)
        spatial = height * width
        merge = spatial_merge_size ** 2
        if (height % spatial_merge_size or width % spatial_merge_size
                or len(chunk) != temporal * (spatial // merge)):
            raise ValueError("Huanyu cached video grid/embedding length mismatch")
        group_tokens = spatial // merge
        for piece in chunk.split(group_tokens):
            begin, end = bounds[cursor]
            if end - begin != group_tokens:
                raise ValueError("Huanyu cached video span/grid/embedding length mismatch")
            pieces.append(piece)
            cursor += 1
    return pieces, bounds


def _cached_samples(ids, audio_chunks, vision_chunks, lengths, audio_counts, image_counts,
                    grids, marker_ids, image_token_id, spatial_merge_size, hidden_size,
                    *, video_chunks, video_counts, video_grids, video_token_id, native_placeholders=None):
    """Validate EACH sample before merging cached embeddings into token slots."""
    if any(len(counts) != len(ids) for counts in (audio_counts, image_counts, video_counts)):
        raise ValueError("Huanyu cache requires per-sample audio/image/video counts")
    if any(n < 0 for n in audio_counts + image_counts + video_counts):
        raise ValueError("Huanyu cached media counts cannot be negative")
    if native_placeholders is None:
        native_placeholders = [None] * len(ids)
    legacy_chunks = sum(n for n, p in zip(audio_counts, native_placeholders, strict=True) if p is None)
    if sum(audio_counts) != len(audio_chunks) or len(lengths) != legacy_chunks:
        raise ValueError("Huanyu cached audio counts/lengths disagree")
    if sum(image_counts) != len(vision_chunks):
        raise ValueError("Huanyu cached image counts disagree")
    if sum(video_counts) != len(video_chunks):
        raise ValueError("Huanyu cached video counts disagree")
    if video_chunks and video_token_id is None:
        raise ValueError("Huanyu cached videos require the checkpoint video token ID")
    if grids is None:
        if vision_chunks:
            raise ValueError("Huanyu cached images require image_grid_thw")
    elif grids.ndim != 2 or grids.shape != (len(vision_chunks), 3) or torch.any(grids <= 0):
        raise ValueError("Huanyu cache image_grid_thw does not match image count")
    if video_grids is None:
        if video_chunks:
            raise ValueError("Huanyu cached videos require video_grid_thw")
        video_grids = []
    elif (video_grids.ndim != 2 or video_grids.shape != (len(video_chunks), 3)
          or video_grids.dtype == torch.bool or video_grids.is_floating_point()
          or video_grids.is_complex() or torch.any(video_grids <= 0)):
        raise ValueError("Huanyu cache video_grid_thw does not match video count")
    for chunk in audio_chunks + vision_chunks + video_chunks:
        if chunk.ndim != 2 or chunk.shape[1] != hidden_size or chunk.shape[0] < 1:
            raise ValueError("Huanyu cached embedding shape must be [positive_tokens, hidden_size]")
        if chunk.dtype != torch.bfloat16 or chunk.requires_grad or not torch.isfinite(chunk).all():
            raise ValueError("Huanyu cached embeddings must be frozen finite BF16 tensors")
    frame_lengths = iter(lengths)
    samples, ac, vc, dc = [], 0, 0, 0
    for row, na, nv, nd, placeholder in zip(ids, audio_counts, image_counts, video_counts, native_placeholders):
        audio = audio_chunks[ac:ac + na]
        vision = vision_chunks[vc:vc + nv]
        if placeholder is None:
            for chunk in audio:
                frames = next(frame_lengths)
                if frames <= 0 or chunk.shape[0] != ((frames + 3) // 4) // 2:
                    raise ValueError("Huanyu cached audio token length disagrees with real frame length")
            markers = marker_ids
        else:
            markers = dict(marker_ids, placeholder_token_id=placeholder)
        abounds = find_audio_bounds(row, [len(x) for x in audio], **markers)
        vbounds = _image_spans(row, image_token_id)
        if len(vbounds) != nv:
            raise ValueError("Huanyu cached image spans do not match per-sample image counts")
        for i, (chunk, (begin, end)) in enumerate(zip(vision, vbounds)):
            patches = int(grids[vc + i].prod())
            if patches % spatial_merge_size ** 2 or patches // spatial_merge_size ** 2 != len(chunk) or end - begin != len(chunk):
                raise ValueError("Huanyu cached image span/grid/embedding length mismatch")
        video, dbounds = _cached_video_spans(
            row, video_chunks[dc:dc + nd], video_grids[dc:dc + nd], video_token_id, spatial_merge_size,
        )
        ordered = sorted(zip(abounds + vbounds + dbounds, audio + vision + video), key=lambda pair: pair[0][0])
        samples.append(([chunk for _, chunk in ordered], [span for span, _ in ordered]))
        ac += na
        vc += nv
        dc += nd
    return samples


def install_huanyu_forward(module, *, start_token_id, end_token_id, placeholder_token_id, encode_audio=None,
                           use_precompute=False, image_token_id=None, spatial_merge_size=2,
                           require_audio_only=False, video_token_id=None):
    """Install a model-instance-only wrapper; no HF class or shared file changes."""
    if getattr(module, _FLAG, False):
        return module
    if encode_audio is None:
        from .audio_runtime import encode_huanyu_audio

        encode_audio = encode_huanyu_audio
    embedding = module.get_input_embeddings()
    original_forward = module.forward
    marker_ids = dict(start_token_id=start_token_id, end_token_id=end_token_id,
                      placeholder_token_id=placeholder_token_id)
    if use_precompute and (image_token_id is None or spatial_merge_size < 1):
        raise ValueError("Huanyu precompute requires image token ID and spatial merge size")
    if video_token_id is not None and video_token_id in (image_token_id, start_token_id, end_token_id, placeholder_token_id):
        raise ValueError("Huanyu video token ID must differ from image/audio token IDs")
    if use_precompute and require_audio_only:
        raise ValueError("Trainable Huanyu audio requires online encoding, not cached embeddings")
    reported_audio_modes = set()

    def report_audio(chunks, mode):
        # Report only after HF consumed the injected embeddings successfully.
        # Tensor metadata adds no norm reduction or device synchronization.
        if not chunks or mode in reported_audio_modes:
            return
        reported_audio_modes.add(mode)
        print(f"[huanyu-audio] component=embedding_injection phase=executed pid={os.getpid()} "
              f"mode={mode} chunks={len(chunks)} audio_tokens={sum(x.shape[0] for x in chunks)} "
              f"dtype={chunks[0].dtype} audio_requires_grad={any(x.requires_grad for x in chunks)} "
              f"grad_enabled={torch.is_grad_enabled()} alignment=verified", flush=True)

    def inject_audio(embedding_module, args, output):
        active = _ACTIVE_AUDIO.get()
        if active is None or active["owner"] is not module:
            return None
        if not args or not torch.equal(args[0], active["ids"]):
            raise RuntimeError("Huanyu embedding lookup does not match the validated input_ids")
        if not isinstance(output, torch.Tensor) or output.ndim != 3:
            raise ValueError("Huanyu audio insertion requires token embeddings [B,S,H]")
        if output.shape[:2] != active["ids"].shape:
            raise ValueError("Huanyu token embedding batch/sequence shape does not match input_ids")
        active["calls"] += 1
        if active["calls"] != 1:
            raise RuntimeError("Huanyu audio forward unexpectedly looked up token embeddings more than once")
        rows = []
        for row, (chunks, bounds) in zip(output, active["samples"]):
            aligned = [chunk.to(device=row.device, dtype=row.dtype) for chunk in chunks]
            rows.append(insert_audio_embeddings(row, aligned, bounds) if chunks else row)
        return torch.stack(rows)

    embedding.register_forward_hook(inject_audio)

    @wraps(getattr(original_forward, "__func__", original_forward))
    def forward(self, *args, **kwargs):
        cache_enabled = kwargs.pop("huanyu_cache_enabled", None)
        context_data = {k: _unwrap(kwargs.pop(k)) for k in tuple(kwargs) if k.startswith("huanyu_context_")}
        scheme01_placeholders = _lengths(kwargs.pop("huanyu_scheme01_audio_placeholder_id", None))
        cached_audio = kwargs.pop("huanyu_cached_audio_embeds", None)
        cached_vision = kwargs.pop("huanyu_cached_vision_embeds", None)
        image_counts = kwargs.pop("huanyu_cached_image_counts", None)
        cached_video = kwargs.pop("huanyu_cached_video_embeds", None)
        video_counts = kwargs.pop("huanyu_cached_video_counts", None)
        features = kwargs.pop("huanyu_audio_features", None)
        lengths = kwargs.pop("huanyu_audio_lengths", None)
        chunk_counts = kwargs.pop("huanyu_audio_chunk_counts", None)
        # Stored prompt bounds may precede batch left-padding. Re-scan the actual
        # training ids rather than reusing stale offsets or decoded strings.
        kwargs.pop("huanyu_audio_bounds", None)
        kwargs.pop("image_bound", None)
        kwargs.pop("video_bound", None)
        for name in ("_precomputed_audio_embeds", "_precomputed_vision_embeds"):
            if kwargs.pop(name, None) is not None:
                raise ValueError("Huanyu forward does not accept Whisper/unverified embedding caches")
        for name in ("audio_features", "audio_feature_lens", "audio_bounds"):
            value = kwargs.pop(name, None)
            if value is not None and (not hasattr(value, "__len__") or len(value)):
                raise ValueError(f"Unexpected legacy {name}; select the Huanyu processor/dataset")
        for name in ("pixel_values", "pixel_values_videos", "image_grid_thw", "video_grid_thw"):
            if name in kwargs:
                kwargs[name] = _flatten_visual(kwargs[name], name)

        ids = args[0] if args else kwargs.get("input_ids")
        if ids is None or not isinstance(ids, torch.Tensor) or ids.ndim != 2:
            raise ValueError("Huanyu training requires input_ids [B,S] and use_remove_padding=false")
        if "position_ids" in kwargs:
            kwargs["position_ids"] = restore_huanyu_aqa_positions(kwargs["position_ids"], ids)
        if kwargs.get("inputs_embeds") is not None:
            raise ValueError("Huanyu forward builds audio embeddings from input_ids; inputs_embeds is unsupported")
        if use_precompute:
            modes = _lengths(cache_enabled)
            if len(modes) != ids.shape[0] or any(mode not in (1, 2, 3) for mode in modes):
                raise ValueError("Huanyu strict cache mode requires cached inputs for every sample; no online fallback")
            if modes.count(2) != len(scheme01_placeholders):
                raise ValueError("Missing or extra B800 cache placeholder metadata")
            native_ids = iter(scheme01_placeholders)
            if _feature_chunks(features) or any(kwargs.get(key) is not None for key in ("pixel_values", "pixel_values_videos")):
                raise ValueError("Huanyu cached forward received raw encoder inputs; no online fallback")
            if (any(kwargs.get(key) is not None and kwargs[key].numel() for key in ("image_grid_thw", "video_grid_thw"))
                    and kwargs.get("position_ids") is None):
                raise ValueError("Huanyu cached images/videos require processor-generated multimodal position_ids")
            # VeRL concatenates each media key over just the rows that supply it.
            # Keep the row indices when unpacking each format, then run HF once.
            context_rows = [i for i, mode in enumerate(modes) if mode == 3]
            cached_rows = [i for i, mode in enumerate(modes) if mode != 3]
            mixed = bool(context_rows and cached_rows)
            if mixed and 1 in modes:
                raise ValueError("context prefill can only be mixed with B800 audio-row replay")
            samples = [None] * len(modes)
            prefills = None
            if cached_rows:
                cached_samples = _cached_samples(
                    ids[cached_rows] if mixed else ids, _feature_chunks(cached_audio), _feature_chunks(cached_vision),
                    _lengths(lengths), _lengths(chunk_counts), _lengths(image_counts),
                    kwargs.get("image_grid_thw"), marker_ids, image_token_id, spatial_merge_size,
                    embedding.weight.shape[-1],
                    video_chunks=_feature_chunks(cached_video),
                    video_counts=_lengths(video_counts) if video_counts is not None else [0] * len(cached_rows),
                    video_grids=kwargs.get("video_grid_thw"), video_token_id=video_token_id,
                    native_placeholders=[next(native_ids) if modes[i] == 2 else None for i in cached_rows],
                )
                for i, sample in zip(cached_rows, cached_samples, strict=True):
                    samples[i] = sample
            if context_rows:
                from .context_inputs import actor_samples

                context_ids = ids[context_rows] if mixed else ids
                mask = kwargs.get("attention_mask")
                if mixed and isinstance(mask, torch.Tensor) and mask.shape == ids.shape:
                    mask = mask[context_rows]
                context_samples, schedules, actual_ids = actor_samples(
                    context_ids, context_data, embedding.weight.shape[-1], mask,
                )
                per_row = [None] * len(modes)
                for i, sample, schedule in zip(context_rows, context_samples, schedules, strict=True):
                    samples[i] = sample
                    per_row[i] = schedule
                prefills = tuple(per_row)
                # Re-feed IDs only change the model input. PPO retains the original labels.
                if actual_ids is not context_ids:
                    if mixed:
                        ids = ids.clone()
                        ids[context_rows] = actual_ids
                    else:
                        ids = actual_ids
                    if args:
                        args = (ids, *args[1:])
                    else:
                        kwargs["input_ids"] = ids
            active = {"owner": self, "ids": ids, "samples": samples, "calls": 0}
            if prefills is not None:
                active["scheduled_prefills"] = prefills
            token = _ACTIVE_AUDIO.set(active)
            try:
                output = original_forward(*args, **kwargs)
                if active["calls"] != 1:
                    raise RuntimeError("HF forward did not consume Huanyu cached embeddings")
                report_audio(_feature_chunks(cached_audio), "cached_frozen")
                return output
            finally:
                _ACTIVE_AUDIO.reset(token)
        if any(value is not None for value in (cache_enabled, cached_audio, cached_vision, image_counts,
                                               cached_video, video_counts)):
            raise ValueError("Huanyu cached inputs require HUANYU_USE_PRECOMPUTE=1 on training workers")
        batch, lens = _prepare_features(features, lengths)
        actual_counts = (ids == start_token_id).sum(dim=1).tolist()
        if require_audio_only:
            if batch is None or any(count == 0 for count in actual_counts):
                raise ValueError("Huanyu audio training requires audio in every AQA sample on every rank")
            if any(kwargs.get(key) is not None and kwargs[key].numel() for key in
                   ("pixel_values", "pixel_values_videos", "image_grid_thw", "video_grid_thw")):
                raise ValueError("Huanyu audio training requires AQA audio-only inputs; image/video inputs are unsupported")
        if chunk_counts is not None:
            counts = _lengths(chunk_counts)
            if counts != actual_counts:
                raise ValueError(f"Huanyu per-sample audio counts {counts} != token-span counts {actual_counts}")
            if sum(counts) != (len(lens) if lens is not None else 0):
                raise ValueError("Huanyu per-sample audio counts do not match feature chunks")
        elif batch is not None and ids.shape[0] != 1:
            raise ValueError("Mixed-batch Huanyu audio requires per-sample huanyu_audio_chunk_counts")
        has_audio_markers = bool(((ids == start_token_id) | (ids == end_token_id)).any())
        if batch is None:
            if has_audio_markers:
                raise ValueError("Audio tokens are present but Huanyu audio features are missing")
            return original_forward(*args, **kwargs)
        if not has_audio_markers:
            raise ValueError("Huanyu audio features are present but audio tokens are missing")

        chunks = list(encode_audio(self, batch, lens))
        if len(chunks) != len(lens):
            raise ValueError("Huanyu encoder returned a different number of audio chunks")
        samples, cursor = [], 0
        for row in ids:
            count = int((row == start_token_id).sum())
            sample_chunks = chunks[cursor:cursor + count]
            bounds = find_audio_bounds(row, [chunk.shape[0] for chunk in sample_chunks], **marker_ids)
            samples.append((sample_chunks, bounds))
            cursor += count
        if cursor != len(chunks):
            raise ValueError(f"Huanyu audio token spans {cursor} != encoded chunks {len(chunks)}")
        active = {"owner": self, "ids": ids, "samples": samples, "calls": 0}
        token = _ACTIVE_AUDIO.set(active)
        try:
            output = original_forward(*args, **kwargs)
            if active["calls"] != 1:
                raise RuntimeError("HF forward did not consume Huanyu audio through the input embedding module")
            report_audio(chunks, "online_trainable" if require_audio_only else "online_frozen")
            return output
        finally:
            _ACTIVE_AUDIO.reset(token)

    module.forward = MethodType(forward, module)
    setattr(module, _FLAG, True)
    print(f"[huanyu-audio] component=embedding_injection phase=installed pid={os.getpid()} "
          f"cache={use_precompute} trainable={require_audio_only} forward=padded", flush=True)
    return module
