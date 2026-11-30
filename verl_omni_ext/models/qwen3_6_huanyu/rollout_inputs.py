"""Contract Huanyu rollout media using the original request's media metadata.

Training keeps expanded tokens. vLLM's MiniCPM-o prompt replacement consumes one
literal per original image/audio item; one audio item can contain several 30s
chunks. Token adjacency alone cannot recover that item boundary. This hook is
scoped to Huanyu processors and leaves other models' server calls unchanged.
"""

from collections.abc import Mapping
from functools import wraps
import inspect
import logging
from numbers import Integral

from .audio_chunking import plan_audio_chunks, prepare_audio_waveform


logger = logging.getLogger(__name__)
_IMAGE_PATTERN = "(<image>./</image>)"
_AUDIO_PATTERN = "(<audio>./</audio>)"
_VIDEO_PATTERN = "(<video>./</video>)"
_HOOK_FLAG = "_huanyu_metadata_contraction"
_MISSING = object()


def _install_native_expansion():
    from verl_omni_ext.models.qwen3_6_huanyu.prompt_expansion import install_huanyu_prompt_expansion
    install_huanyu_prompt_expansion()


def _field(value, key):
    if isinstance(value, Mapping):
        return value.get(key, _MISSING)
    return getattr(value, key, _MISSING)


def _sampling_overrides(server):
    """Bridge controls omitted by Omni's AR SamplingParams construction.

    Use the server's serialized rollout config, not driver environment variables:
    an existing Ray cluster does not inherit later shell exports. Defaults remain
    untouched, and the Huanyu processor guard keeps reward servers out of scope.
    """
    config = _field(server, "config")
    overrides = {}
    ignore_eos = _field(config, "ignore_eos")
    if ignore_eos is not _MISSING:
        if not isinstance(ignore_eos, bool):
            raise ValueError("Huanyu rollout.ignore_eos must be a boolean")
        if ignore_eos:
            overrides["ignore_eos"] = True
    side = _field(_field(config, "engine_kwargs"), "q36_sampling")
    min_tokens = _field(side, "min_tokens")
    if min_tokens is not _MISSING:
        if isinstance(min_tokens, bool) or not isinstance(min_tokens, Integral) or min_tokens < 0:
            raise ValueError("Huanyu engine_kwargs.q36_sampling.min_tokens must be a nonnegative integer")
        overrides["min_tokens"] = int(min_tokens)
    seed = _field(side, "seed")
    if seed is not _MISSING:
        if isinstance(seed, bool) or not isinstance(seed, Integral) or not 0 <= seed < 2**63:
            raise ValueError("Huanyu engine_kwargs.q36_sampling.seed must be an integer in [0, 2**63)")
        overrides["seed"] = int(seed)
    return overrides


def _output_mode(server):
    engine_kwargs = _field(_field(server, "config"), "engine_kwargs")
    return _field(_field(engine_kwargs, "vllm_omni"), "output_mode")


def _require_autoregressive_mode(server):
    # _ar_mode is a private implementation detail, absent in some servers.
    # An explicit AR rollout config can establish the mode without this flag;
    # it must never override an existing False flag or a conflicting config.
    flag = getattr(server, "_ar_mode", _MISSING)
    mode = _output_mode(server)
    flag_text = "<missing>" if flag is _MISSING else repr(flag)
    mode_text = "<missing>" if mode is _MISSING else repr(mode)
    details = (
        f"server={type(server).__module__}.{type(server).__name__} "
        f"_ar_mode={flag_text} "
        f"config.engine_kwargs.vllm_omni.output_mode={mode_text}"
    )
    reason = None
    if flag is not _MISSING and flag is not True and flag is not False:
        reason = "the server's private mode flag is not a boolean"
    elif flag is False:
        reason = "the server explicitly reports non-AR mode; config cannot override it"
    elif mode is not _MISSING and mode is not None and mode != "ar":
        reason = "the rollout config explicitly selects a non-AR or unknown output mode"
    elif flag is not True and mode != "ar":
        reason = "neither the private mode flag nor the rollout config confirms AR mode"
    if reason:
        raise RuntimeError(
            f"Huanyu rollout requires the autoregressive server mode: {reason}; {details}"
        )
    if not getattr(server, "_huanyu_mode_reported", False):
        logger.info("Huanyu rollout mode verified: %s", details)
        server._huanyu_mode_reported = True


def _ids(value, name):
    if hasattr(value, "tolist"):
        value = value.tolist()
    result = list(value)
    if any(isinstance(item, bool) or not isinstance(item, Integral) or item < 0 for item in result):
        raise TypeError(f"Huanyu {name} must be a flat sequence of non-negative token IDs")
    return [int(item) for item in result]


def _media_items(data, name):
    value = data.get(name)
    if value is None:
        return []
    if not isinstance(value, (list, tuple)):
        raise TypeError(f"Huanyu rollout multi_modal_data[{name!r}] must be a list of media items")
    return list(value)


def _audio_waveform(item, processor):
    sr = int(processor.sampling_rate)
    if isinstance(item, tuple) and len(item) == 2 and isinstance(item[1], Integral):
        item, actual_sr = item
        if int(actual_sr) != sr:
            raise ValueError(f"Huanyu rollout audio sampling rate {actual_sr} != processor rate {sr}")
    if getattr(item, "ndim", None) != 1:
        raise TypeError("Huanyu rollout audio must be a decoded one-dimensional waveform")
    return item


def _audio_chunk_options(processor):
    return dict(
        sampling_rate=int(processor.sampling_rate),
        n_fft=int(processor.n_fft),
        hop_length=int(processor.hop_length),
        chunk_seconds=processor.audio_chunk_seconds,
        encoder_downsample=int(processor.audio_encoder_downsample),
        projector_downsample=int(processor.audio_projector_downsample),
    )


def _audio_chunk_lengths(item, processor):
    waveform = _audio_waveform(item, processor)
    return [chunk.tokens for chunk in plan_audio_chunks(len(waveform), **_audio_chunk_options(processor))]


def _prepare_audio_media(processor, media):
    """Forward the same padded waveform used to count training placeholders.

    Changing only the span count would leave vLLM extracting a zero-token tail.
    Copy only affected containers: sibling generations can share this request,
    and ordinary waveforms must retain their original identity.
    """
    if not isinstance(media, Mapping):
        raise TypeError("Huanyu rollout multi_modal_data must be a mapping")
    audios = _media_items(media, "audio")
    if not audios:
        return media
    prepared = None
    options = _audio_chunk_options(processor)
    for index, item in enumerate(audios):
        waveform = _audio_waveform(item, processor)
        chunks = plan_audio_chunks(len(waveform), **options)
        padding = sum(chunk.padding_samples for chunk in chunks)
        if not padding:
            continue
        waveform, _ = prepare_audio_waveform(waveform, **options)
        if prepared is None:
            prepared = list(audios)
        prepared[index] = (waveform, item[1]) if isinstance(item, tuple) else waveform
        logger.info("Huanyu rollout audio item %d: zero-padded short final chunk by %d samples", index, padding)
    if prepared is None:
        return media
    updated = dict(media)
    updated["audio"] = tuple(prepared) if isinstance(media["audio"], tuple) else prepared
    return updated


def contract_rollout_prompt(processor, prompt_ids, multi_modal_data):
    """Return contracted IDs without modifying the expanded training IDs.

    Audio chunk counts/lengths come from each original waveform. Image spans
    must each contain only Qwen image-pad tokens. Missing, extra, malformed or
    wrongly sized spans raise before generation; no span merging/truncation or
    fallback to the old Whisper prompt scanner is performed.
    """
    if not isinstance(multi_modal_data, Mapping):
        raise TypeError("Huanyu rollout multi_modal_data must be a mapping")
    videos = _media_items(multi_modal_data, "video")
    video_groups = []
    video_pattern, video_pad = [], None
    if videos:
        if not callable(getattr(processor, "_video", None)):
            raise ValueError("Huanyu rollout video requires the temporal-pair processor")
        video_inputs = processor._video(videos)
        for grid in video_inputs["video_grid_thw"]:
            count = int(grid[1:].prod()) // processor.spatial_merge_size ** 2
            video_groups.append([count] * int(grid[0]))
        video_pad = int(processor.video_token_id)
        video_pattern = _ids(processor.tokenizer.encode(_VIDEO_PATTERN, add_special_tokens=False), "video pattern")
        if not video_pattern:
            raise ValueError("Huanyu rollout video pattern must tokenize to non-empty IDs")
    images = _media_items(multi_modal_data, "image")
    audios = _media_items(multi_modal_data, "audio")
    groups = [_audio_chunk_lengths(audio, processor) for audio in audios]
    ids = _ids(prompt_ids, "prompt_ids")
    marker_names = ("vision_start_token_id", "vision_end_token_id", "image_token_id",
                    "audio_start_token_id", "audio_end_token_id", "audio_placeholder_token_id")
    vs, ve, image_pad, aus, aue, audio_pad = _ids(
        [getattr(processor, name) for name in marker_names], "media markers"
    )
    if len({vs, ve, image_pad, aus, aue, audio_pad}) != 6:
        raise ValueError("Huanyu media markers must be distinct")
    if video_pad is not None and video_pad in (vs, ve, image_pad, aus, aue, audio_pad):
        raise ValueError("Huanyu video marker must be distinct from image/audio markers")
    image_pattern = _ids(processor.tokenizer.encode(_IMAGE_PATTERN, add_special_tokens=False), "image pattern")
    audio_pattern = _ids(processor.tokenizer.encode(_AUDIO_PATTERN, add_special_tokens=False), "audio pattern")
    if not image_pattern or not audio_pattern:
        raise ValueError("Huanyu rollout media patterns must tokenize to non-empty sequences")

    output = []
    image_index = video_index = audio_index = index = 0
    while index < len(ids):
        token = ids[index]
        if token == vs and index + 1 < len(ids) and ids[index + 1] == video_pad:
            if video_index >= len(video_groups):
                raise ValueError("Huanyu rollout has more video spans than video items")
            for count in video_groups[video_index]:
                end = index + count + 1
                if (index >= len(ids) or ids[index] != vs or end >= len(ids) or ids[end] != ve
                        or any(value != video_pad for value in ids[index + 1:end])):
                    raise ValueError("Huanyu rollout video temporal-group spans do not match the processed video grid")
                index = end + 1
            output.extend(video_pattern)
            video_index += 1
        elif token == vs:
            if image_index >= len(images):
                raise ValueError("Huanyu rollout has more image spans than image items")
            end = index + 1
            while end < len(ids) and ids[end] == image_pad:
                end += 1
            if end == index + 1 or end >= len(ids) or ids[end] != ve:
                raise ValueError(f"Huanyu rollout has a malformed image span at token {index}")
            output.extend(image_pattern)
            image_index += 1
            index = end + 1
        elif token == aus:
            if audio_index >= len(groups):
                raise ValueError("Huanyu rollout has more audio spans than original audio items")
            for chunk_index, length in enumerate(groups[audio_index]):
                end = index + length + 1
                if (index >= len(ids) or ids[index] != aus or end >= len(ids)
                        or ids[end] != aue or any(value != audio_pad for value in ids[index + 1:end])):
                    raise ValueError(
                        f"Huanyu rollout audio item {audio_index} chunk {chunk_index} does not match "
                        f"{length} placeholder tokens at position {index}"
                    )
                index = end + 1
            output.extend(audio_pattern)
            audio_index += 1
        elif token in (ve, aue, image_pad, video_pad):
            raise ValueError(f"Huanyu rollout has an unmatched media marker at token {index}")
        else:
            if (ids[index:index + len(image_pattern)] == image_pattern
                    or ids[index:index + len(audio_pattern)] == audio_pattern
                    or (video_pattern and ids[index:index + len(video_pattern)] == video_pattern)):
                raise ValueError(
                    f"Huanyu rollout contains an unexpanded media literal at token {index}; "
                    "the processor must expand every media item before generation"
                )
            output.append(token)
            index += 1
    if image_index != len(images) or video_index != len(videos) or audio_index != len(audios):
        raise ValueError(
            f"Huanyu rollout media/span counts differ: images={image_index}/{len(images)}, "
            f"videos={video_index}/{len(videos)}, audios={audio_index}/{len(audios)}"
        )
    return output


def _install_on_server_class(server_class):
    # Some versions export a Ray ActorClass rather than the Python class.
    # Methods must be patched on the class Ray actually instantiates.
    modified = getattr(getattr(server_class, "__ray_metadata__", None), "modified_class", None)
    target = modified if modified is not None else server_class
    if not inspect.isclass(target):
        raise RuntimeError("Huanyu rollout hook requires a Python server class or Ray modified_class")

    method_name = "_preprocess_input"
    original = getattr(target, method_name, None)
    if not callable(original):
        # Some servers keep preprocessing inline in their async generate().
        method_name = "generate"
        original = getattr(target, method_name, None)
    if not callable(original):
        raise RuntimeError(
            f"Unsupported Huanyu rollout server {target.__module__}.{target.__name__}: "
            "neither _preprocess_input nor generate is available"
        )
    if getattr(original, _HOOK_FLAG, False):
        return
    signature = inspect.signature(original)
    required = {"self", "prompt_ids"}
    if method_name == "_preprocess_input":
        required.add("multi_modal_data")
        async_method = False
        supported_kind = not inspect.iscoroutinefunction(original) and not inspect.isasyncgenfunction(original)
    else:
        required.update(("image_data", "audio_data"))
        async_method = True
        supported_kind = inspect.iscoroutinefunction(original) or inspect.iscoroutinefunction(inspect.unwrap(original))
    if not required.issubset(signature.parameters) or not supported_kind:
        raise RuntimeError(f"Unsupported vLLM-Omni server {method_name} signature/kind: {signature}")

    def contract_arguments(self, args, kwargs):
        processor = getattr(getattr(self, "model_config", None), "processor", None)
        if not getattr(processor, "_huanyu_training_processor", False):
            return None
        # 双工由 unit 流构造 session；AR 媒体展开仅用于单工请求。
        duplex_mode = _output_mode(self) == "duplex"
        if not duplex_mode:
            _install_native_expansion()
            _require_autoregressive_mode(self)
        bound = signature.bind(self, *args, **kwargs)
        bound.apply_defaults()
        sampling_overrides = _sampling_overrides(self)
        if sampling_overrides:
            params = bound.arguments.get("sampling_params")
            if not isinstance(params, Mapping):
                raise RuntimeError("Huanyu EOS/length controls require a sampling_params mapping on the server call")
            # Do not mutate a request dictionary shared by sibling generations.
            params = dict(params)
            for key, value in sampling_overrides.items():
                params.setdefault(key, value)
            bound.arguments["sampling_params"] = params
            if not getattr(self, "_huanyu_sampling_reported", False):
                print(f"[huanyu-sampling] ignore_eos={params.get('ignore_eos', False)} "
                      f"min_tokens={params.get('min_tokens', 0)} "
                      f"response_length={_field(_field(self, 'config'), 'response_length')} "
                      f"seed={params.get('seed', 'engine_default')} "
                      "source=rollout_config/q36_sampling scope=huanyu", flush=True)
                self._huanyu_sampling_reported = True
        if duplex_mode:
            if not getattr(self, "_huanyu_duplex_reported", False):
                logger.info(
                    "Huanyu media contraction skipped: duplex output mode builds its own unit stream"
                )
                self._huanyu_duplex_reported = True
            return bound
        if method_name == "_preprocess_input":
            media = bound.arguments["multi_modal_data"]
        else:
            media = {
                kind: bound.arguments[key]
                for kind, key in (("image", "image_data"), ("audio", "audio_data"), ("video", "video_data"))
                if bound.arguments.get(key) is not None
            }
        prepared_media = _prepare_audio_media(processor, media)
        if prepared_media is not media:
            if method_name == "_preprocess_input":
                bound.arguments["multi_modal_data"] = prepared_media
            else:
                bound.arguments["audio_data"] = prepared_media["audio"]
        original_ids = bound.arguments["prompt_ids"]
        contracted = contract_rollout_prompt(processor, original_ids, prepared_media)
        if _media_items(prepared_media, "video") and not getattr(self, "_huanyu_video_hooks_ready", False):
            # Tokenization runs in the server process, whereas engine_hooks
            # may first load in a separate inference worker. Bind the same
            # frontend and full-range prompt updater before server dispatch.
            from .video_rollout import install_huanyu_video_rollout

            install_huanyu_video_rollout()
            self._huanyu_video_hooks_ready = True
            logger.info("Huanyu video server hooks verified: prompt_updates=native_full_ranges_v1")
        bound.arguments["prompt_ids"] = contracted
        if not getattr(self, "_huanyu_contraction_reported", False):
            logger.info("Huanyu metadata-aware rollout prompt contraction: %d -> %d tokens", len(original_ids), len(contracted))
            self._huanyu_contraction_reported = True
        return bound

    if async_method:
        # Keep our local qualname/module: Ray must serialize the wrapper, not
        # resolve the unpatched server method by its original module path.
        @wraps(original, assigned=("__name__", "__doc__", "__annotations__"))
        async def preprocess(self, *args, **kwargs):
            bound = contract_arguments(self, args, kwargs)
            if bound is None:
                return await original(self, *args, **kwargs)
            return await original(*bound.args, **bound.kwargs)
    else:
        @wraps(original, assigned=("__name__", "__doc__", "__annotations__"))
        def preprocess(self, *args, **kwargs):
            bound = contract_arguments(self, args, kwargs)
            if bound is None:
                return original(self, *args, **kwargs)
            return original(*bound.args, **bound.kwargs)

    setattr(preprocess, _HOOK_FLAG, True)
    setattr(target, method_name, preprocess)
    try:
        source = inspect.getsourcefile(target)
    except (TypeError, OSError):
        source = "<dynamic class>"
    logger.info(
        "Huanyu rollout input hook installed: %s.%s method=%s source=%s",
        target.__module__, target.__name__, method_name, source,
    )


def install_huanyu_rollout_inputs():
    """Install a Huanyu-gated in-memory hook; no upstream source files change."""
    from verl_omni.workers.rollout.vllm_rollout.vllm_omni_async_server import vLLMOmniHttpServer

    _install_on_server_class(vLLMOmniHttpServer)
