"""Compact scoring requests for Huanyu's explicitly selected text rewards.

The naive reward manager reads the last trajectory's response/mask and metadata.
It does not consume processor features, prompt tensors or multimodal positions.
Keep training/TQ feature construction separate and leave other reward managers
and functions on their original path. No upstream files are modified.
"""

from functools import wraps
import importlib
import inspect
import os
import random
import time


_FLAG = "_huanyu_text_reward_lowmem"
_TEXT_REWARDS = {
    ("pkg://verl_omni_ext.reward.functions", "compute_score"),
    ("pkg://verl_omni_ext.reward.genrm_verifier", "compute_score"),
    ("pkg://verl_omni_ext.reward", "compute_score"),
}
_NAIVE_MODULES = {
    "pkg://verl_omni.reward_loop.reward_manager",
    "pkg://verl.experimental.reward_loop.reward_manager",
}


def _get(config, *keys, default=None):
    for key in keys:
        if config is None:
            return default
        config = config.get(key, default) if hasattr(config, "get") else getattr(config, key, default)
    return config


def _supports_text_reward(worker):
    if os.environ.get("HUANYU_TEXT_REWARD_LOWMEM", "1").lower() in {"0", "false"}:
        return False
    if not getattr(getattr(worker, "processor", None), "_huanyu_training_processor", False):
        return False
    reward = _get(worker.config, "reward")
    return (
        _get(reward, "reward_manager", "name") == "naive"
        and _get(reward, "reward_manager", "source", default="register") == "register"
        and _get(reward, "reward_manager", "module", "path") in _NAIVE_MODULES
        and (
            _get(reward, "custom_reward_function", "path"),
            _get(reward, "custom_reward_function", "name"),
        ) in _TEXT_REWARDS
    )


def _build_text_reward_data(outputs, kwargs):
    """Match the last row of the native padded batch without building other rows.

    Preserve native padding lengths even for multi-output trajectories: naive
    selects data[-1:] and derives the valid response length from the mask tail.
    Object arrays intentionally keep nested metadata as one item, rather than
    letting numpy expand/copy arbitrary prompt/media containers.
    """
    import numpy as np
    import torch
    from tensordict import TensorDict
    from verl import DataProto

    final = outputs[-1]
    response_width = max(len(output.response_ids) for output in outputs)
    sequence_width = max(len(output.prompt_ids) + len(output.response_ids) for output in outputs)
    responses = torch.zeros((1, response_width), dtype=torch.int64)
    responses[0, :len(final.response_ids)] = torch.tensor(final.response_ids, dtype=torch.int64)
    attention_mask = torch.zeros((1, sequence_width), dtype=torch.int64)
    attention_mask[0, :len(final.prompt_ids) + len(final.response_ids)] = 1

    def item(value):
        array = np.empty(1, dtype=object)
        array[0] = value
        return array

    metadata = {}
    for key in ("data_source", "reward_model", "extra_info", "reward_scores"):
        if key in kwargs:
            value = kwargs[key]
            metadata[key] = item(dict(value) if isinstance(value, dict) else value)
    metadata.update({
        "__num_turns__": np.array([final.num_turns]),
        "tool_extra_fields": item(dict(final.extra_fields)),
        "prompt_len": np.array([len(final.prompt_ids)]),
        "response_len": np.array([len(final.response_ids)]),
    })
    return DataProto(
        batch=TensorDict({"responses": responses, "attention_mask": attention_mask}, batch_size=1),
        non_tensor_batch=metadata,
    )


def _wrap_compute_score(original):
    # Keep a local qualname: Ray must serialize this wrapper rather than resolve
    # the unpatched upstream method by module/name in a fresh worker process.
    @wraps(original, assigned=("__name__", "__doc__", "__annotations__"))
    async def compute_score(self, outputs, kwargs):
        if not _supports_text_reward(self):
            return await original(self, outputs, kwargs)
        final = outputs[-1]
        if final.reward_score is not None or self.reward_loop_worker_handles is None:
            return None
        started = time.perf_counter()
        data = _build_text_reward_data(outputs, kwargs)
        if not getattr(self, "_huanyu_text_reward_lowmem_reported", False):
            print(f"[huanyu-text-reward] pid={os.getpid()} compact=true "
                  "media_preprocess=false position_ids=false last_output_only=true", flush=True)
            self._huanyu_text_reward_lowmem_reported = True
        handle = random.choice(self.reward_loop_worker_handles)
        result = await handle.compute_score.remote(data)
        final.reward_score = result["reward_score"]
        final.extra_fields["reward_extra_info"] = result["reward_extra_info"]
        final.metrics.compute_score = time.perf_counter() - started

    setattr(compute_score, _FLAG, True)
    return compute_score


def install_compute_score_patch():
    """Install in processor setup, including Ray's actual TQ backing class."""
    candidates = []
    for module_name, class_name in (
        ("verl.experimental.agent_loop.agent_loop", "AgentLoopWorker"),
        ("verl.trainer.ppo.v1.agent_loop_tq", "AgentLoopWorkerTQ"),
    ):
        cls = getattr(importlib.import_module(module_name), class_name)
        if isinstance(cls, type):
            candidates.append(cls)
        modified = getattr(getattr(cls, "__ray_metadata__", None), "modified_class", None)
        if modified is not None:
            candidates.append(modified)
    installed = 0
    for cls in dict.fromkeys(candidates):
        original = getattr(cls, "_compute_score", None)
        if not callable(original):
            continue
        if not getattr(original, _FLAG, False):
            if not inspect.iscoroutinefunction(original):
                raise RuntimeError(f"Unsupported non-async {cls.__name__}._compute_score")
            original = _wrap_compute_score(original)
        # Explicitly assign inherited wrappers to the backing class as well,
        # so actor export carries the patched method.
        setattr(cls, "_compute_score", original)
        installed += 1
    if not installed:
        raise RuntimeError("No AgentLoopWorker._compute_score target was found")
    return installed
