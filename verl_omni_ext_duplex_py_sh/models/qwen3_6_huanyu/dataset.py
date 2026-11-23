"""Raw-media dataset for Huanyu; no Whisper embedding cache is consumed."""

from copy import deepcopy
from io import BytesIO
import os

import numpy as np
from verl.utils.dataset.rl_dataset import RLHFDataset


def _video_helpers():
    # Media decoding is independent of the audio encoder. Keep the exact same
    # frame sampler for message expansion and actual frame extraction.
    from . import video_decode
    return video_decode


def video_prompt_parts(item, sampling_rate):
    from .processor import AUDIO_PATTERN, VIDEO_PATTERN
    helper = _video_helpers()
    spec = helper.video_spec_from_item(item)
    parts = [VIDEO_PATTERN]
    if helper.use_audio_in_video() and helper.extract_video_audio(spec, sampling_rate) is not None:
        parts.append(AUDIO_PATTERN)
    return parts


def _image(item):
    from PIL import Image
    value = item.get("image")
    if value is None and item.get("bytes") is not None:
        value = BytesIO(item["bytes"])
    if value is None:
        raise ValueError("Huanyu image message has no image payload")
    if isinstance(value, Image.Image):
        return value.convert("RGB")
    with Image.open(value) as source:
        return source.convert("RGB")


def _audio(item, sampling_rate):
    value = item.get("audio")
    if value is None:
        value = item.get("audio_url")
    if value is None:
        value = item.get("bytes")
    if value is None:
        raise ValueError("Huanyu audio message has no audio payload")
    if isinstance(value, np.ndarray):
        actual_rate = int(item.get("sampling_rate", sampling_rate))
        array = value
    elif isinstance(value, str) and "::" in value:
        import zarr
        archive_path, member_id = value.split("::", 1)
        store = zarr.storage.ZipStore(archive_path, mode="r")
        try:
            group = zarr.open(store=store, mode="r")[f"{member_id}.wav"]
            array = np.asarray(group["audio"], dtype=np.float32)
            actual_rate = int(group.attrs.get("sampling_rate", group.attrs.get("sample_rate", sampling_rate)))
        finally:
            store.close()
    else:
        import librosa
        source = BytesIO(value) if isinstance(value, (bytes, bytearray)) else os.fspath(value)
        array, actual_rate = librosa.load(source, sr=sampling_rate, mono=True)
    array = np.asarray(array, dtype=np.float32)
    if array.ndim == 2:
        array = array.mean(axis=0 if array.shape[0] < array.shape[1] else 1)
    if array.ndim != 1 or not np.isfinite(array).all():
        raise ValueError("Huanyu audio must decode to finite mono samples")
    if actual_rate != sampling_rate:
        import librosa
        array = librosa.resample(array, orig_sr=actual_rate, target_sr=sampling_rate)
    return np.ascontiguousarray(array, dtype=np.float32)


def decode_huanyu_media(row, sampling_rate=16000):
    """Decode an OmniMix parquet row with the SAME readers as training.

    Used by offline precompute; keys are derived from processed tensors, so
    cross-modality column order does not affect lookup. Video frames and optional
    video audio use the current sampler just like the dataset below.
    """
    if sampling_rate != 16000:
        raise ValueError("Verified Huanyu checkpoint expects sampling_rate=16000")
    images, videos, audios = [], [], []
    for item in row.get("images") or []:
        images.append(_image(item if isinstance(item, dict) else {"image": item}))
    for item in row.get("audios") or []:
        audios.append(_audio(item if isinstance(item, dict) else {"audio": item}, sampling_rate))
    for item in row.get("videos") or []:
        helper = _video_helpers()
        spec = helper.video_spec_from_item(item if isinstance(item, dict) else {"video": item})
        videos.append(np.stack([np.asarray(frame.convert("RGB")) for frame in helper.sample_frames(spec)]))
        if helper.use_audio_in_video():
            waveform = helper.extract_video_audio(spec, sampling_rate)
            if waveform is not None:
                audios.append(waveform)
    return images, videos, audios


def _filter_huanyu_prompt_shard(dataset_cls, state, rows, workers):
    """Ray CPU task: reconstruct only the filter context, never the dataset loader."""
    from datasets import Dataset

    context = object.__new__(dataset_cls)
    context.__dict__.update(state)
    context.num_workers = workers
    # Dataset.map serializes the closure through RLHFDataset.__getstate__.
    context.serialize_dataset = False
    return context._prompt_filter_statuses(Dataset.from_list(rows))


class Qwen36HuanyuOmniRLHFDataset(RLHFDataset):
    """Keep upstream schema and decode images/audio/video without old caches."""

    def maybe_filter_out_long_prompts(self, dataframe=None):
        if not self.filter_overlong_prompts or self.processor is None:
            return super().maybe_filter_out_long_prompts(dataframe)

        from collections import Counter
        from .training_logging import get_training_logger

        status_column = "__huanyu_prompt_filter_status"
        if status_column in dataframe.column_names:
            raise ValueError(f"Reserved dataset column: {status_column}")
        if not len(dataframe):
            return dataframe

        from .prompt_filter_cache import decision_cache_path, read_decisions, write_decisions
        cache_path = decision_cache_path(self, dataframe)
        statuses = read_decisions(cache_path, len(dataframe))
        if statuses is not None:
            get_training_logger(__name__).info("Reusing Huanyu prompt-filter decisions: %s", cache_path)
        else:
            if self.config.get("huanyu_filter_use_ray", False):
                statuses = self._ray_prompt_filter_statuses(dataframe)
            else:
                statuses = self._prompt_filter_statuses(dataframe)
            write_decisions(cache_path, statuses)
        if len(statuses) != len(dataframe):
            raise RuntimeError("Huanyu prompt filter returned an incomplete status list")
        result = dataframe.select([i for i, status in enumerate(statuses) if status == "keep"])
        get_training_logger(__name__).info(
            "Huanyu prompt filter: input=%d kept=%d excluded=%s",
            len(dataframe), len(result), dict(Counter(statuses)))
        return result

    def _ray_prompt_filter_statuses(self, dataframe):
        import ray
        from ray.util.scheduling_strategies import NodeAffinitySchedulingStrategy
        from .training_logging import get_training_logger

        if not ray.is_initialized():
            raise RuntimeError("huanyu_filter_use_ray requires an existing Ray connection")
        nodes = sorted(
            (node for node in ray.nodes() if node["Alive"] and node["Resources"].get("CPU", 0) >= 1),
            key=lambda node: node["NodeID"],
        )[:len(dataframe)]
        if not nodes:
            raise RuntimeError("No live CPU nodes for Huanyu prompt filtering")
        # Avoid serializing RLHFDataset.__getstate__, the full dataframe, loader
        # state or Arrow cache paths that may exist only on the driver's node.
        keys = ("processor", "prompt_key", "image_key", "video_key", "audio_key",
                "image_patch_size", "config", "apply_chat_template_kwargs",
                "tool_schemas", "mm_processor_kwargs", "max_prompt_length")
        state_ref = ray.put({key: getattr(self, key) for key in keys})
        remote_filter = ray.remote(_filter_huanyu_prompt_shard)
        refs, offset = [], 0
        try:
            for index, node in enumerate(nodes):
                # Contiguous slices and submission-order ray.get preserve the
                # original row order regardless of remote completion order.
                end = len(dataframe) * (index + 1) // len(nodes)
                workers = min(self.num_workers or int(node["Resources"]["CPU"]),
                              int(node["Resources"]["CPU"]), end - offset)
                get_training_logger(__name__).info(
                    "Huanyu Ray filter: node=%s rows=[%d,%d) workers=%d",
                    node["NodeManagerAddress"], offset, end, workers)
                refs.append(remote_filter.options(
                    num_cpus=workers, max_retries=0,
                    scheduling_strategy=NodeAffinitySchedulingStrategy(node["NodeID"], soft=False),
                ).remote(type(self), state_ref, dataframe.select(range(offset, end)).to_list(), workers))
                offset = end
            shards = ray.get(refs)
        except BaseException:
            for ref in refs:
                ray.cancel(ref, force=True)
            raise
        return [status for shard in shards for status in shard]

    def _prompt_filter_statuses(self, dataframe):
        from verl.utils.tokenizer import build_multimodal_processor_inputs

        status_column = "__huanyu_prompt_filter_status"

        def inspect_prompt(doc):
            try:
                # Each filter process runs independently. Avoid multiplying
                # large torch thread pools across all processes.
                import torch
                if torch.get_num_threads() != 1:
                    torch.set_num_threads(1)
                # The upstream builder mutates nested messages and media dicts.
                # Dataset.map persists those mutations even when we return only
                # a status column. Keep raw placeholders for __getitem__.
                messages = self._build_messages(deepcopy(doc), key=self.prompt_key)
                images, videos, audios = self._process_multi_modal_info(
                    messages, self.image_patch_size, self.config)
                # A normal exclusion, not an exception from the processor.
                if self.processor.has_short_audio_chunk(audios):
                    return {status_column: "short_audio_chunk"}
                kwargs = dict(self.apply_chat_template_kwargs)
                if self.tool_schemas is not None:
                    kwargs["tools"] = self.tool_schemas
                prompt = self.processor.apply_chat_template(
                    messages, add_generation_prompt=True, tokenize=False, **kwargs)
                if images is None and videos is None and audios is None:
                    ids = self.processor.tokenizer(
                        text=prompt, add_special_tokens=False,
                        return_attention_mask=False)["input_ids"]
                else:
                    ids = build_multimodal_processor_inputs(
                        self.processor, text=[prompt], images=images, videos=videos,
                        audio=audios, mm_processor_kwargs={
                            **self.mm_processor_kwargs, "huanyu_length_only": True})["input_ids"][0]
                status = "keep" if len(ids) <= self.max_prompt_length else "overlong"
                return {status_column: status}
            except Exception as exc:
                # Preserve upstream skip-on-processing-error behaviour, but
                # report counts instead of one traceback for each bad row.
                return {status_column: f"processing_error:{type(exc).__name__}:{exc}"}

        checked = dataframe.map(inspect_prompt, num_proc=self.num_workers,
                                desc=f"Checking Huanyu prompts (limit={self.max_prompt_length})")
        return list(checked[status_column])

    @classmethod
    def _process_multi_modal_info(cls, messages, image_patch_size, config):
        kwargs = config.get("mm_processor_kwargs", {}) if config is not None else {}
        sampling_rate = int((kwargs or {}).get("sampling_rate", 16000))
        if sampling_rate != 16000:
            raise ValueError("Verified Huanyu checkpoint expects sampling_rate=16000")
        images, videos, audios = [], [], []
        for message in messages:
            content = message.get("content")
            if not isinstance(content, list):
                continue
            for item in content:
                kind = item.get("type")
                if kind == "image":
                    images.append(_image(item))
                elif kind == "audio":
                    audios.append(_audio(item, sampling_rate))
                elif kind == "video":
                    helper = _video_helpers()
                    spec = helper.video_spec_from_item(item)
                    # Keep the clip boundary: the frontend pairs adjacent real
                    # frames before the vision encoder, not duplicated images.
                    videos.append(np.stack([np.asarray(frame.convert("RGB")) for frame in helper.sample_frames(spec)]))
                    if helper.use_audio_in_video():
                        waveform = helper.extract_video_audio(spec, sampling_rate)
                        if waveform is not None:
                            audios.append(waveform)
        return images or None, videos or None, audios or None
