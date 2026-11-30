'样本丢弃可观测性（CONCLUSIONS0904_REALDATA.md 附录 O.4）。'
from __future__ import annotations

import atexit
import collections
import logging
import os
import threading
import time

logger = logging.getLogger(__name__)

_LOCK = threading.Lock()
_DROPS: "collections.Counter[tuple]" = collections.Counter()
_BY_REASON: "collections.Counter[str]" = collections.Counter()
_EVENTS: "collections.Counter[tuple]" = collections.Counter()
_FIRST_TS = [None]
_LAST_EMIT_TS = [0.0]
_LAST_EMIT_TOTAL = [0]


def _flag(name, default):
    return os.environ.get(name, default)


def _enabled():
    return os.environ.get("OMNI_DATALOADER") == "1" and _flag("OMNI_DROP_STATS", "1") not in ("0", "false", "False", "FALSE", "off")


def _every():
    try:
        return max(1, int(_flag("OMNI_DROP_STATS_EVERY", "200")))
    except ValueError:
        return 200


def _interval():
    try:
        return max(0.0, float(_flag("OMNI_DROP_STATS_INTERVAL_S", "300")))
    except ValueError:
        return 300.0


def record_drop(reason, source=None):
    """记一次样本丢弃。**只计数**，调用方的返回值/控制流一律不受影响。"""
    if not _enabled():
        return
    try:
        rs = str(reason)
        key = (rs, str(source) if source is not None else "-")
        with _LOCK:
            if _FIRST_TS[0] is None:
                _FIRST_TS[0] = time.time()
            _DROPS[key] += 1
            _BY_REASON[rs] += 1
            rc = _BY_REASON[rs]
            total = sum(_DROPS.values())
            due = (total - _LAST_EMIT_TOTAL[0]) >= _every()
            old_enough = (time.time() - _LAST_EMIT_TS[0]) >= _interval()
        if rc == 1 or (rc & (rc - 1)) == 0:
            logger.warning("[drop-stats:reason] reason=%s source=%s count=%d",
                           rs, key[1], rc)
        if due and old_enough:
            emit("periodic")
    except Exception:
        pass


def record_event(event, source=None):
    '记一次**非丢弃**事件（样本仍然产出）。同样只计数、不改控制流。'
    if not _enabled():
        return
    try:
        es = str(event)
        key = (es, str(source) if source is not None else "-")
        with _LOCK:
            _EVENTS[key] += 1
            ec = sum(v for (e, _s), v in _EVENTS.items() if e == es)
        if ec == 1 or (ec & (ec - 1)) == 0:
            logger.warning("[drop-stats:event] event=%s source=%s count=%d",
                           es, key[1], ec)
    except Exception:
        pass


def snapshot():
    with _LOCK:
        drops = dict(_DROPS)
        events = dict(_EVENTS)
        first = _FIRST_TS[0]
    by_reason = collections.Counter()
    by_source = collections.Counter()
    for (reason, source), n in drops.items():
        by_reason[reason] += n
        by_source[source] += n
    return {
        "pid": os.getpid(),
        "total": sum(drops.values()),
        "by_reason": dict(by_reason.most_common()),
        "by_source": dict(by_source.most_common()),
        "by_reason_source": {"%s | %s" % k: v
                             for k, v in sorted(drops.items(), key=lambda kv: -kv[1])},
        "since": first,
        "elapsed_s": round(time.time() - first, 1) if first else 0.0,
        "events": {"%s | %s" % k: v
                   for k, v in sorted(events.items(), key=lambda kv: -kv[1])},
        "events_total": sum(events.values()),
    }


def emit(tag="manual"):
    """把当前计数打到日志。没有丢弃时不打（避免刷屏）。"""
    if not _enabled():
        return
    try:
        snap = snapshot()
        if not snap["total"] and not snap.get("events_total"):
            return
        with _LOCK:
            _LAST_EMIT_TS[0] = time.time()
            _LAST_EMIT_TOTAL[0] = snap["total"]
        logger.warning(
            "[drop-stats:%s] pid=%s total_dropped=%d elapsed=%ss\n"
            "  by_reason        : %s\n"
            "  by_source        : %s\n"
            "  by_reason+source : %s\n"
            "  events(not drops): %s",
            tag, snap["pid"], snap["total"], snap["elapsed_s"],
            snap["by_reason"], snap["by_source"], snap["by_reason_source"],
            snap.get("events"))
    except Exception:
        pass


def _atexit():
    emit("atexit")


if os.environ.get("OMNI_DATALOADER") == "1":
    atexit.register(_atexit)


def record_itembuilder_failed(reason=None, source=None, *args, **kwargs):
    record_drop(reason, source)


def record_itembuilder_input(*args, **kwargs):
    pass


def record_itembuilder_output(*args, **kwargs):
    pass
