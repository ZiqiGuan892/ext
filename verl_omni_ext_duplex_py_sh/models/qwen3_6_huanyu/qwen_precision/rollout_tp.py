"""解析 worker 实际使用的 rollout TP，供 actor 数值对齐使用。"""
from contextlib import contextmanager
from contextvars import ContextVar

_ROLLOUT_TP = ContextVar("huanyu_rollout_tp", default=None)


def _positive_tp(value):
    try:
        tp = int(str(value))
    except (TypeError, ValueError) as exc:
        raise ValueError(f"Rollout tensor parallel size must be a positive integer, got {value!r}") from exc
    if tp <= 0:
        raise ValueError(f"Rollout tensor parallel size must be positive, got {tp}")
    return tp


@contextmanager
def rollout_tp_scope(value):
    token = _ROLLOUT_TP.set(_positive_tp(value))
    try:
        yield
    finally:
        _ROLLOUT_TP.reset(token)


def effective_rollout_tp():
    value = _ROLLOUT_TP.get()
    if value is None:
        raise RuntimeError("Streaming actor alignment requires the resolved rollout TP from the worker config")
    return value
