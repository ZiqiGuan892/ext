"""Do not retain unused processor features while vLLM generation is pending.

SingleTurnAgentLoop normally collects all features from Continuous Token prompt
rendering and builds a SGLang video payload. vLLM/vLLM-Omni consume raw media,
so that collection keeps an unused second representation alive across generation
and can put it into AgentLoopOutput/TQ as well. Disable only the optional output
collector; the native processor, token validation, raw media and postprocessing
still run unchanged. This neither caches data nor limits trajectory concurrency.
"""

from functools import wraps
import importlib
import inspect
import os


_FLAG = "_huanyu_generation_features_lowmem"
_REPORTED = False


def _get(config, *keys, default=None):
    for key in keys:
        if config is None:
            return default
        config = config.get(key, default) if hasattr(config, "get") else getattr(config, key, default)
    return config


def _can_omit_features(loop):
    if os.environ.get("HUANYU_GENERATION_LOWMEM", "1").lower() in {"0", "false"}:
        return False
    if not getattr(getattr(loop, "processor", None), "_huanyu_training_processor", False):
        return False
    backend = _get(loop.rollout_config, "name")
    if backend not in {"vllm", "vllm_omni"}:
        return False
    # A teacher may use SGLang even when the policy uses vLLM. Preserve its
    # processor payload instead of guessing which teacher will consume it.
    if _get(loop.config, "distillation", "enabled", default=False):
        return False
    return True


def _wrap_initial_tokens(original):
    signature = inspect.signature(original)
    if "mm_inputs_out" not in signature.parameters or not inspect.iscoroutinefunction(original):
        raise RuntimeError("Unsupported SingleTurnAgentLoop.ct_build_initial_tokens contract")

    # Keep a local qualname so Ray serializes the patched function by value.
    @wraps(original, assigned=("__name__", "__doc__", "__annotations__"))
    async def build(self, *args, **kwargs):
        global _REPORTED
        if not _can_omit_features(self):
            return await original(self, *args, **kwargs)
        bound = signature.bind(self, *args, **kwargs)
        collector = bound.arguments.get("mm_inputs_out")
        # Only the native single-turn run's fresh collector is expendable.
        # Leave explicit pre-populated/custom collectors alone.
        if isinstance(collector, dict) and not collector:
            bound.arguments["mm_inputs_out"] = None
            if not _REPORTED:
                print(f"[huanyu-generation-memory] pid={os.getpid()} "
                      f"backend={_get(self.rollout_config, 'name')} "
                      "feature_capture=false raw_media_retained=true", flush=True)
                _REPORTED = True
        return await original(*bound.args, **bound.kwargs)

    setattr(build, _FLAG, True)
    return build


def install_generation_memory_patch():
    """Called from Huanyu processor setup in each AgentLoop worker process."""
    module = importlib.import_module("verl.experimental.agent_loop.single_turn_agent_loop")
    cls = module.SingleTurnAgentLoop
    original = cls.ct_build_initial_tokens
    if getattr(original, _FLAG, False):
        return False
    # Patch the single-turn class, not the shared base: tool-agent and custom
    # loops may consume processor output in ways unknown to this optimization.
    cls.ct_build_initial_tokens = _wrap_initial_tokens(original)
    return True
