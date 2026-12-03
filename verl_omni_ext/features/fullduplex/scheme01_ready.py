"""Keep B800 sampler state unchanged on discarded chunked-prefill rows."""
from contextvars import ContextVar
from functools import wraps
from importlib import import_module
from inspect import iscoroutinefunction


_runner = ContextVar("b800_active_runner", default=None)


def _wrap_method(method):
    if iscoroutinefunction(method):
        @wraps(method)
        async def call(self, *args, **kwargs):
            token = _runner.set(self)
            try:
                return await method(self, *args, **kwargs)
            finally:
                _runner.reset(token)
    else:
        @wraps(method)
        def call(self, *args, **kwargs):
            token = _runner.set(self)
            try:
                return method(self, *args, **kwargs)
            finally:
                _runner.reset(token)
    call._b800_runner_context = True
    return call


def install_runner_context():
    for module, cls_name in (
        ("vllm_omni.platforms.npu.worker.npu_model_runner", "OmniNPUModelRunner"),
        ("vllm_omni.platforms.npu.worker.npu_ar_model_runner", "NPUARModelRunner"),
    ):
        try:
            cls = getattr(import_module(module), cls_name, None)
        except ModuleNotFoundError as exc:
            if exc.name != module and not module.startswith(exc.name + "."):
                raise
            continue
        for name in ("execute_model", "sample_tokens"):
            method = getattr(cls, name, None)
            if method is not None and not getattr(method, "_b800_runner_context", False):
                setattr(cls, name, _wrap_method(method))


def discarded_rows(model, nrows):
    """Return B800 row indices to leave untouched by the stateful sampler."""
    ready = {}
    for index in range(nrows):
        state = model._minicpmo50_duplex_state_for_row(index)
        if getattr(state, "_b800_sampling_context", None) is not None:
            ready[index] = getattr(state, "_b800_sampling_ready", None)
    if not ready:
        return frozenset()
    runner = _runner.get()
    count = getattr(runner, "num_discarded_requests", None)
    indices = getattr(getattr(runner, "discard_request_indices", None), "np", None)
    if count is None or indices is None:
        if getattr(runner, "use_async_scheduling", False):
            raise RuntimeError("B800 async sampling requires explicit runner discard metadata")
        if any(type(flag) is not bool for flag in ready.values()):
            raise RuntimeError("B800 sampler lacks both runner discard metadata and a scheduled unit receipt")
        return frozenset(row for row, flag in ready.items() if not flag)

    total = getattr(getattr(runner, "input_batch", None), "num_reqs", None)
    if total != nrows or not 0 <= count <= min(nrows, len(indices)):
        raise RuntimeError("B800 discard metadata does not match the active sampling batch")
    discarded = {int(i) for i in indices[:count]}
    if len(discarded) != count or any(i < 0 or i >= nrows for i in discarded):
        raise RuntimeError("Invalid B800 runner discard indices")
    if any(ready[row] is False for row in ready.keys() - discarded):
        raise RuntimeError("Runner accepted a B800 sampling row before the complete unit reached the model")
    return frozenset(discarded & ready.keys())
