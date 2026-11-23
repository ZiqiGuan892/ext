"""集合通信探针：按 rank、按 ProcessGroup 记录每一次**低层**集合通信（类型 + 序号）。

为什么需要它（2026-10-11 的结论）
================================
训练第 1 步 ``compute_log_prob`` 的集合通信死锁，两组 rank 卡在**类型不同**的
集合通信上：音频 rank 12-15 停在 `ALLREDUCE`，HCCL 报文的 `seq_num 2874` 在
**23 个轮次里逐字相同**（run#8..run#68，跨越全部修复）⇒ 确定性分叉，不是竞态。
图像 rank 0-11 停在某个 `AllGather`。缺口只剩：「**第 2874 个到底是谁发的、
什么类型**」。静态读代码已锁到 dp 通信器上唯一一对相邻的
AllReduce/AllGather（`engine_workers.py:198 all_reduce(loss,AVG)` 与
`torch_functional.py:473 all_gather_object`），但没有实测就无法判定。

这个探针把缺口变成一行日志：**每个 ProcessGroup 各自计数**（与 c10d 内部的
`seq_num` 同语义，因为 c10d 的序号也是 per-ProcessGroup 递增的），于是跨 rank
比对「同一个 pg 的同一个 seq」那几行，`op=` 不同的那一处就是分叉点::

    [verl-omni] coll-trace rank=3  pg=1(size=16) seq=2874 op=allreduce  n=1  numel=1
    [verl-omni] coll-trace rank=12 pg=1(size=16) seq=2874 op=allgather  n=1  numel=512
    ...

打开方式（**默认完全关闭**，对现有跑法零影响）
==============================================
::

    export Q36_COLL_TRACE=1                 # 打开
    export Q36_COLL_TRACE_MIN_SEQ=2800      # 可选：只记 seq >= 这个值的行（压体积）
    export Q36_COLL_TRACE_MAX=20000         # 可选：每个 rank 最多打这么多行
    export Q36_COLL_TRACE_MARK=1            # 可选：另外标注高层 API（all_gather_object 等）

推荐用法（死锁在 seq≈2874，所以只开一个窄窗口，体积可忽略）::

    Q36_COLL_TRACE=1 Q36_COLL_TRACE_MIN_SEQ=2800 Q36_COLL_TRACE_MAX=200

**但绝对序号过滤这条路是错的**（2026-10-11 23:00 实测推翻了它）。死结在于
`MIN_SEQ` 是**绝对序号**，而不同 ProcessGroup 的序号量级差着数量级：run#70 实测
`seq>=2800` 这个窗口**只抓到 vLLM 推理引擎的 TP=4 组** —— 24 个
`Worker_TP0..TP3` 进程、`numel=2048`（hidden size）的 allreduce，一共 4800 行；
而**训练侧的 FSDP/dp 组在同一时刻序号还没到 2800**，一条都没打出来。把 `MIN_SEQ`
调小又会被推理引擎的几万条淹没。所以下面第二种模式才是正解。

第二种模式：**每 pg 环形缓冲 + 定时原子快照**（死锁现场取证用）
------------------------------------------------------------------------
不管序号大小，每个 pg 只保留最后 `Q36_COLL_TRACE_TAIL` 条（默认 30），由守护线程
每 `Q36_COLL_TRACE_DUMP_SEC` 秒把快照**原子写**（`tmp` + `os.replace`，读到的永远是完整
文件）到 `$Q36_COLL_TRACE_DUMP_DIR/coll_tail_r<rank>_p<pid>.txt`。进程被卡死时，
最后一份快照里每个 pg 的**最后一条就是它正阻塞在的那次集合通信** —— 跨 rank 比对同一
pg 的「最后一条」，`seq=`/`op=` 不同处即分叉点，且**完全不依赖绝对序号**::

    Q36_COLL_TRACE=1 Q36_COLL_TRACE_DUMP_SEC=20 Q36_COLL_TRACE_TAIL=30

快照目录默认取 `dirname($Q36_STALL_DUMP_LOG)`（launch2.sh 已经把它设成日志路径，
是共享盘 ⇒ 两个节点都写得进来），再退到 `/tmp/q36runs`。

为什么包**低层** `ProcessGroup` 方法而不是只包 `torch.distributed.*`
--------------------------------------------------------------------
c10d 的 `seq_num` 数的是 ProcessGroup 上的低层算子调用，FSDP2 的 all-gather
走的是 `pg._allgather_base`，所以在 `ProcessGroup` 这一层包才**覆盖全部**，
且序号语义与 HCCL 报文里的 `seq_num` 对得上。`torch.distributed.all_gather_object`
这类高层函数只做**标注**（`coll-trace-mark`），不参与计数，否则会把
「一次高层调用 → 两次低层调用」算重，序号就对不上了。

安全
====
- 默认 off：`install()` 直接 return False，不碰任何对象、不写 `_PATCH_REGISTRY`
  ⇒ 对 `VERL_OMNI_EXT_PATCH_STRICT=1` 的启动自检完全无副作用。
- 打开后也只**读**环境变量 + 包一层透传函数（返回值原样返回），不改任何行为。
- 每一个 `setattr` 都单独 try/except：某个 torch 版本不允许写 `ProcessGroup`
  时自动退回「只包模块级函数」，不会把训练搞挂。
- 快照线程是 `daemon=True`，整轮循环包在 try/except 里、睡够才写、写失败只记一次日志：
  它**不能**拖住进程退出，也不能因为盘满之类把训练带崩。
"""
from __future__ import annotations

import logging
import os
import threading
import time
from collections import deque

logger = logging.getLogger(__name__)

_ENV_ON = "Q36_COLL_TRACE"
_FLAG = "_verl_omni_q36_coll_trace_installed"
_DUMP_FN = "_verl_omni_q36_coll_trace_dump"
_WRAP_FLAG = "_q36_coll_trace_wrapped"

# ProcessGroup 上的低层入口：这些才与 c10d 的 per-group seq_num 一一对应。
_PG_OPS = (
    "allreduce",
    "allreduce_coalesced",
    "allgather",
    "allgather_coalesced",
    "_allgather_base",
    "reduce_scatter",
    "_reduce_scatter_base",
    "reduce",
    "broadcast",
    "broadcast_coalesced",
    "alltoall",
    "alltoall_base",
    "gather",
    "scatter",
    "barrier",
    "send",
    "recv",
)

# 模块级高层 API：只标注，不计数（否则低层计数会被算重、序号错位）。
_MODULE_MARKS = ("all_gather_object", "gather_object", "scatter_object_list")

# ── 模式二：每 pg 环形缓冲 + 定时快照（死锁现场取证）────────────────────────
_ENV_DUMP_SEC = "Q36_COLL_TRACE_DUMP_SEC"   # >0 才开快照线程
_ENV_DUMP_DIR = "Q36_COLL_TRACE_DUMP_DIR"   # 快照目录；不设则从 Q36_STALL_DUMP_LOG 推
_ENV_TAIL = "Q36_COLL_TRACE_TAIL"           # 每个 pg 保留多少条（默认 30）
_ENV_PG_SIZES = "Q36_COLL_TRACE_PG_SIZES"   # 可选：只**打印**这些 size 的组（逗号分隔）
_ENV_STACK = "Q36_COLL_TRACE_STACK"         # 可选：命中这些 numel 就打印调用栈（逗号分隔）
_DEFAULT_DUMP_DIR = "/tmp/q36runs"


def _dump_dir() -> str:
    """快照目录：显式设的 > 日志所在目录（共享盘，两个节点都写得进）> /tmp/q36runs。"""
    explicit = os.environ.get(_ENV_DUMP_DIR)
    if explicit:
        return explicit
    log_path = os.environ.get("Q36_STALL_DUMP_LOG")
    if log_path:
        parent = os.path.dirname(os.path.abspath(log_path))
        if parent:
            return parent
    return _DEFAULT_DUMP_DIR


def _int_env(name: str, default: int) -> int:
    try:
        return int(os.environ.get(name, str(default)) or default)
    except ValueError:
        return default


def _env_flag(name: str, default: str = "0") -> bool:
    return os.environ.get(name, default).strip().lower() in ("1", "true", "yes", "on")


def enabled() -> bool:
    """探针是否打开（只读环境变量，可在任何时刻问）。"""
    return _env_flag(_ENV_ON)


def _numel_of(obj) -> int:
    """尽量算出这次集合通信搬了多少元素；认不出来返回 -1，**绝不抛**。"""
    try:
        import torch

        if isinstance(obj, torch.Tensor):
            return int(obj.numel())
        if isinstance(obj, (list, tuple)):
            total = 0
            for item in obj:
                got = _numel_of(item)
                total += got if got >= 0 else 0
            return total
    except Exception:
        pass
    return -1


def _shape_dtype_of(obj) -> str:
    """张量的 shape/dtype（判「这块权重是谁」时比光看 numel 有用）；认不出返回 '?'。"""
    try:
        import torch

        if isinstance(obj, torch.Tensor):
            return f"{tuple(obj.shape)}/{obj.dtype}"
    except Exception:
        pass
    return "?"


def _count_of(obj) -> int:
    """这次调用的张量个数（allreduce 的 bucket 数、allgather 的输出列表长度）。"""
    try:
        import torch

        if isinstance(obj, torch.Tensor):
            return 1
        if isinstance(obj, (list, tuple)):
            return len(obj)
    except Exception:
        pass
    return -1


def install() -> bool:
    """按环境变量决定是否安装探针；幂等。返回 True 表示已装/已开。"""
    if not enabled():
        return False

    try:
        import torch
        import torch.distributed as dist
    except Exception as exc:  # pragma: no cover - 环境问题
        logger.warning("[coll-trace] torch.distributed 不可用，探针未安装: %s", exc)
        return False

    if getattr(dist, _FLAG, False):
        return True

    min_seq = _int_env("Q36_COLL_TRACE_MIN_SEQ", 0)
    max_lines = _int_env("Q36_COLL_TRACE_MAX", 20000)
    tail_n = max(1, _int_env(_ENV_TAIL, 30))
    dump_sec = _int_env(_ENV_DUMP_SEC, 0)
    # 只打印这些 size 的组的流式行（空 = 全打）。注意：**只影响打印**，
    # 计数与环形缓冲照常 ⇒ 序号与「最后一条」都不会因为过滤而走样。
    pg_sizes = set()
    for piece in (os.environ.get(_ENV_PG_SIZES) or "").replace(" ", ",").split(","):
        if piece.strip().lstrip("-").isdigit():
            pg_sizes.add(int(piece))

    # 命中这些 numel（输出或输入分片任一）就打印调用栈：用来回答
    # 「**这次 all-gather 到底是哪一块权重、谁发的**」。默认空 = 不打。
    stack_numels = set()
    for piece in (os.environ.get(_ENV_STACK) or "").replace(" ", ",").split(","):
        if piece.strip().lstrip("-").isdigit():
            stack_numels.add(int(piece))

    # 每个 ProcessGroup 一份 {序、编号、规模}。用 id(pg) 做键：进程内唯一。
    # tail 另存一份「每 pg 最后 tail_n 条」的环形缓冲，给定时快照用。
    state = {
        "pgs": {},
        "printed": 0,
        "marks": {},
        "tail": {},          # idx -> deque[(seq, op, n, numel)]
        "lock": threading.Lock(),
        "stop": False,
    }

    def _rank() -> int:
        try:
            return dist.get_rank()
        except Exception:
            return -1

    def _pg_info(pg):
        key = id(pg)
        info = state["pgs"].get(key)
        if info is None:
            # first = 这个 pg 上的**第一条**集合通信。它是跨 rank 配组的锚：
            # pg 的 idx 只是「本进程发现它的次序」，图像/音频 rank 的代码路径不同，
            # idx 未必一一对应；而「第一条是什么算子在搬多少元素」是稳定的。
            info = {"idx": len(state["pgs"]) + 1, "seq": 0, "size": -1, "first": None}
            # size() 在没初始化的 pg 上可能抛；只探一次，失败就记 -1。
            getter = getattr(pg, "size", None)
            if callable(getter):
                try:
                    info["size"] = int(getter())
                except Exception:
                    pass
            state["pgs"][key] = info
        return info

    def _dump_stack(info, op, numel, extra_num, args) -> None:
        """命中指定 numel 时把调用栈打进日志。

        为什么栈里能看出归属：FSDP2 的 unshard 发生在模块的 pre-forward hook 里，
        而 hook 是由 ``nn.Module._call_impl`` 调起的 —— 也就是**由父模块的 forward
        帧调起来的**。所以栈里带着 ``...DecoderLayer.forward`` / ``vision_tower`` 之类
        的帧，能直接读出「这块权重属于哪个模块」。整段包 try：诊断不许把训练搞挂。
        """
        try:
            import traceback

            shard = _shape_dtype_of(args[1]) if len(args) >= 2 else "?"
            keep = [
                fr
                for fr in traceback.extract_stack()[:-1]
                if os.path.basename(fr.filename) != "coll_probe.py"
            ]
            print(
                f"[coll-trace-stack] rank={_rank()} seq={info['seq']} op={op} numel={numel} "
                f"in_numel={extra_num} shard={shard} 帧数={len(keep)}",
                flush=True,
            )
            # 只留尾部：leaf 在最后，最近 24 帧够走到模型层了。
            for fr in keep[-24:]:
                print(
                    f"[coll-trace-stack]   {fr.filename}:{fr.lineno} in {fr.name}",
                    flush=True,
                )
        except Exception:
            pass

    def _emit(info, op, args, kwargs) -> None:
        first = args[0] if args else None
        n = _count_of(first)
        numel = _numel_of(first)
        # `_allgather_base` 的 args[1] 是**输入分片**张量。它的 numel（分片大小）
        # 是跨 rank 判分叉时最有用的量：能反推「正在 all-gather 的是哪一块权重」。
        extra = ""
        extra_num = -1
        if op in ("_allgather_base", "_reduce_scatter_base", "alltoall_base") and len(args) >= 2:
            extra_num = _numel_of(args[1])
            extra = f" in_numel={extra_num}"
        # 命中指定 numel 就打栈。放在环形缓冲之前：它是要**被日志留住**的证据，
        # 而快照是覆盖写、会被后面的内容冲掉。
        if stack_numels and (numel in stack_numels or extra_num in stack_numels):
            _dump_stack(info, op, numel, extra_num, args)
        # ① 环形缓冲先记 —— **不受任何打印过滤影响**。它的唯一用途是
        #    「卡死那一刻每个 pg 的最后一条是谁」，被 MIN_SEQ/MAX/size 过滤掉
        #    就失去意义了。
        try:
            with state["lock"]:
                buf = state["tail"].get(info["idx"])
                if buf is None:
                    buf = state["tail"][info["idx"]] = deque(maxlen=tail_n)
                if info["first"] is None:
                    info["first"] = (info["seq"], op, n, f"{numel}{extra}")
                buf.append((info["seq"], op, n, f"{numel}{extra}"))
        except Exception:
            pass
        # ② 流式打印（模式一），按需过滤
        if info["seq"] < min_seq:
            return
        if pg_sizes and info["size"] >= 0 and info["size"] not in pg_sizes:
            return
        if max_lines and state["printed"] >= max_lines:
            return
        state["printed"] += 1
        print(
            f"[verl-omni] coll-trace rank={_rank()} pg={info['idx']}(size={info['size']}) "
            f"seq={info['seq']} op={op} n={n} numel={numel}{extra}",
            flush=True,
        )

    installed_pg = 0
    pg_cls = None
    try:
        pg_cls = torch._C._distributed_c10d.ProcessGroup  # type: ignore[attr-defined]
    except Exception as exc:
        # 绝不许静默：低层一条都包不上时，这个探针等于没开。
        # （v1 就是在这一句上踩过：漏了 `import torch`，`torch` 未定义被吞成
        #   `pg_cls=None`，结果「ProcessGroup 方法 0 个」还一路报成功。）
        logger.error("[coll-trace] 取不到 ProcessGroup 类，低层算子将无法记录: %r", exc)

    if pg_cls is not None:
        for name in _PG_OPS:
            orig = getattr(pg_cls, name, None)
            if orig is None or getattr(orig, _WRAP_FLAG, False):
                continue

            def _make(orig_fn, op_name):
                def wrapper(self, *args, **kwargs):
                    # 整段（含 _pg_info）都包在 try 里：诊断代码**任何时候**
                    # 都不许把训练搞挂 —— 计数/打印失败最多少一行日志。
                    try:
                        info = _pg_info(self)
                        info["seq"] += 1
                        _emit(info, op_name, args, kwargs)
                    except Exception:
                        pass
                    return orig_fn(self, *args, **kwargs)

                setattr(wrapper, _WRAP_FLAG, True)
                wrapper.__name__ = op_name
                return wrapper

            try:
                setattr(pg_cls, name, _make(orig, name))
                installed_pg += 1
            except Exception as exc:
                logger.warning("[coll-trace] ProcessGroup.%s 包不上（%s），跳过", name, exc)

    installed_md = 0
    if _env_flag("Q36_COLL_TRACE_MARK"):
        for name in _MODULE_MARKS:
            orig = getattr(dist, name, None)
            if orig is None or getattr(orig, _WRAP_FLAG, False):
                continue

            def _make_mark(orig_fn, mark_name):
                def wrapper(*a, **k):
                    try:
                        state["marks"][mark_name] = state["marks"].get(mark_name, 0) + 1
                        if state["printed"] < max_lines or max_lines == 0:
                            print(
                                f"[verl-omni] coll-trace-mark rank={_rank()} op={mark_name} "
                                f"count={state['marks'][mark_name]}",
                                flush=True,
                            )
                    except Exception:
                        pass
                    return orig_fn(*a, **k)

                setattr(wrapper, _WRAP_FLAG, True)
                wrapper.__name__ = mark_name
                return wrapper

            try:
                setattr(dist, name, _make_mark(orig, name))
                installed_md += 1
            except Exception as exc:
                logger.warning("[coll-trace] dist.%s 包不上（%s），跳过", name, exc)

    # ── 模式二：每 pg 最后 tail_n 条的定时原子快照 ────────────────────────
    # 文件名用 pid（install 时进程组多半还没初始化，_rank() 会返回 -1 ⇒ 不能进文件名，
    # 但**内容**里的 rank 是快照那一刻取的，是真的）。目录优先共享盘，见 _dump_dir()。
    snap_path = os.path.join(_dump_dir(), f"coll_tail_p{os.getpid()}.txt")

    def dump_snapshot() -> str:
        """把「每 pg 最后 tail_n 条」原子写到 snap_path；任何失败只告警，绝不抛。"""
        try:
            with state["lock"]:
                snapshot = {
                    info["idx"]: (info["size"], info["first"], list(state["tail"].get(info["idx"], ())))
                    for info in state["pgs"].values()
                }
            lines = [
                f"# coll-tail pid={os.getpid()} rank={_rank()} t={time.strftime('%Y-%m-%d %H:%M:%S')}",
                f"# pgs={len(snapshot)} tail={tail_n} min_seq={min_seq} max_lines={max_lines}",
            ]
            for idx in sorted(snapshot):
                size, first, buf = snapshot[idx]
                if first:
                    anchor = f"first=seq{first[0]}:{first[1]}(n={first[2]},numel={first[3]})"
                else:
                    anchor = "first=?（这个 pg 还没发过集合通信）"
                lines.append(f"pg={idx} size={size} n_kept={len(buf)} {anchor}")
                lines.extend(f"  seq={seq} op={op} n={n} numel={numel}" for seq, op, n, numel in buf)
            tmp = f"{snap_path}.tmp.{os.getpid()}"
            with open(tmp, "w", encoding="utf-8") as fh:
                fh.write("\n".join(lines) + "\n")
            os.replace(tmp, snap_path)   # 原子：读的人永远拿到完整文件
        except Exception as exc:
            logger.warning("[coll-trace] 快照写失败（不致命，不影响训练）: %r", exc)
        return snap_path

    if dump_sec > 0:

        def _loop():
            # 先睡再写：刚 install 时一个集合通信都没有，立刻写只会得到空文件。
            while not state["stop"]:
                try:
                    time.sleep(dump_sec)
                    dump_snapshot()
                except Exception:
                    pass

        threading.Thread(target=_loop, name="q36-coll-trace-dump", daemon=True).start()

    setattr(dist, _FLAG, True)
    setattr(dist, _DUMP_FN, dump_snapshot)   # 测试/手工取证用：dist._verl_omni_q36_coll_trace_dump()
    print(
        f"[verl-omni] coll-trace installed (rank={_rank()}): ProcessGroup 方法 {installed_pg} 个、"
        f"模块级标注 {installed_md} 个；min_seq={min_seq} max_lines={max_lines} "
        f"pg_sizes={sorted(pg_sizes) or '全部'}；栈探针={sorted(stack_numels) or '关'}；"
        f"快照={'每 %ds 一次 -> %s' % (dump_sec, snap_path) if dump_sec > 0 else '关'}。"
        "格式: [verl-omni] coll-trace rank=.. pg=<idx>(size=..) seq=<n> op=<type> n=<..> numel=<..>",
        flush=True,
    )
    return True
