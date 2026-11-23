from __future__ import annotations
# -*- coding: utf-8 -*-
#
# Copyright (c) 2026, MiniCPM-O migration (data-audio agent).
"""[方案②-B] build_item + collate 合并进同一个 CPU worker 子进程的组合 Processor。

背景（见 docs/MiniCPM-O音频数据device隔离排查记录.md）：
  build_item 原本跑在主进程的 cache daemon 线程（datapipe.py 的 cache thread），
  device_target=Ascend 而后台线程无昇腾 stream → 随机崩
  `Stream for stream id[0] has not been created` / `mem_manager_ is null`。
  device_target 是**进程级**状态，主进程不能切 CPU（会废掉训练主线程），
  逐点 .cpu() 也无效（msadapter 无 per-tensor device，按全局 device_target 派发）。
  唯一出路：把 build_item 挪进一个 device_target=CPU 的子进程 —— 复用
  ParallelWithBufferDataPipe 已经存在的那个 collator worker（datapipe.py:203 的
  torch.multiprocessing.Process，fork 出来自动 device_target=CPU），零新增 fork 点。

关键（probe 实证，见 ci/test_case/minicpm_o_audio_parallel_process_cpu_probe.py）：
  fork 出来的 worker 虽然 device_target 自动=CPU，但 use_pyboost **继承父进程=True**
  （msadapter/configs.py 的 USE_PYBOOST 是 import 期常量）。msadapter 算子派发看
  pyboost 不看 device_target → full_like / arange / where / roll / masked_fill_ 全部
  `unregistered`。必须在 worker 里显式 set_pyboost(False)，见 ensure_cpu_execution_unit。

载荷契约：
  上游  (key, raw_data, ds_name)   <- dataloader_audio.ItemBuilderDataPipe（打 ds_name 标签）
  内部  (key, built_item)          -> UnpadCollectProcessor（原样，datapipe.py 零改动）
"""

import multiprocessing as _mp
import os as _os
import sys as _sys
import threading as _threading
import traceback

from multimodal_common.dataset.datapipe import Processor, UnpadCollectProcessor
from multimodal_common.utils.logger import init_logger

logger = init_logger()

try:
    from multimodal_common.dataset.audio.qwen35_sample_filter import (
        Qwen35AudioSampleFilterError as _Qwen35AudioSampleFilterError,
    )
    _TYPED_FILTER_PASSTHROUGH = (_Qwen35AudioSampleFilterError,)
except Exception:
    _Qwen35AudioSampleFilterError = None
    _TYPED_FILTER_PASSTHROUGH = ()

try:
    from multimodal_common.utils.drop_stats import record_itembuilder_failed as _record_itembuilder_failed
except Exception:
    _record_itembuilder_failed = None


def _record_typed_filter(reason):
    """记一次类型化过滤；遥测不可用或本身抛错都不得影响数据流。"""
    if _record_itembuilder_failed is None:
        return
    try:
        _record_itembuilder_failed(reason)
    except Exception:
        pass


_CPU_READY = False


def _diag(msg):
    """裸写 fd=2，绕开 logging/tqdm。worker 里任何诊断输出都必须用它，见 _sanitize_logging_after_fork。"""
    try:
        _os.write(2, f'[BuildThenCollate] {msg}\n'.encode())
    except Exception:
        pass


def _sanitize_logging_after_fork():
    """★ 修复 fork 死锁：worker 里第一次调 logger.* 会永久挂起。

    栈证据（py-spy dump data_process_0）：
        acquire (tqdm/std.py:104)  ← 死等
        external_write_mode (tqdm/std.py:736)
        write (tqdm/std.py:720)
        emit (mindspeed_llm/training/utils.py:187)     ← tqdm.write(msg)
        ... logging ...
        ensure_cpu_execution_unit (build_then_collate.py:83)

    成因：megatron_adaptor.py:786 把 CustomHandler.emit 换成了 tqdm.write 版，
    tqdm 用一把**全局锁**串行化输出。POSIX fork 只复制调用线程 —— 若 fork 那一刻
    父进程另一个线程正持有该锁，子进程拿到的是「已锁定且持锁者不存在」的锁副本，
    于是 worker 第一次写日志就永久阻塞，且 dataloader 表现为静默 hang（无栈无报错）。
    这也解释了历史上的随机性：成败取决于 fork 瞬间父进程有没有线程在写日志。

    两步消毒（只在子进程执行）：
      1) 给 tqdm 换一把全新的锁 —— 解开继承来的死锁；
      2) 把所有 logger 的 handler 换成裸 StreamHandler(stderr) —— build_item 内部
         大量 logger.error/warning（如 per-sample try/except）才不会再踩同一个雷。
    """
    try:
        from tqdm import tqdm as _tqdm
        _tqdm.set_lock(_threading.RLock())
    except Exception:
        pass

    try:
        import logging
        safe = logging.StreamHandler(_sys.stderr)
        safe.setFormatter(logging.Formatter('%(levelname)s:%(name)s:%(message)s'))
        for name in [None] + list(logging.root.manager.loggerDict.keys()):
            lg = logging.getLogger(name)
            if lg.handlers:
                lg.handlers[:] = [safe]
    except Exception:
        pass


def ensure_cpu_execution_unit():
    """把**当前进程**的算子派发钉到 CPU（幂等；只在 fork 出来的数据 worker 里动手）。

    ★ 绝不调 mindspore.set_context(device_target=...)：
      fork 出来的 worker 的 device_target 本就自动=CPU（probe 的 [worker/raw] 未调
      set_context 即报 device_target=CPU 实证）。而真实训练主进程在 fork 前已初始化
      HCCL 通信组，在这种「fork-after-HCCL」子进程里再调 set_context 会触发 mindspore
      C++ 层 std::terminate（`terminate called without an active exception`，Python
      try/except 抓不住）→ worker 静默 abort、dataloader 不出数。msadapter 自己的
      DataLoader worker（utils/data/_utils/worker.py）也从不调 set_context，只调
      set_pyboost —— 本函数对齐这个已验证安全的模式。

    只做两件事：
      1) msadapter.configs.set_pyboost(False)   ★ 关键
         —— USE_PYBOOST 是 import 期常量（父进程 Ascend → True），fork 子进程原样继承
            → 算子派发到 mindspore.mint.*（昇腾向）却跑在 CPU 后端 → unregistered。
            probe P1/P2(pyboost=True)=7 FAIL，P3(+set_pyboost False)=2 FAIL，实锤。
      2) msadapter.ops.other.DEVICE_TARGET = "CPU"
         —— roll() 据 ops/other.py import 期缓存的 DEVICE_TARGET 在 numpy.roll(CPU) 与
            ops.roll(仅昇腾) 间二选一；不改它，set_pyboost(False) 反而把 roll 推到昇腾。

    ⚠ 主进程保护：USE_PYBOOST 是**进程级**状态。ParallelWithBufferDataPipe.process
      被 thread 模式和 process 模式共用，thread 模式下 processor 跑在主进程线程里，
      在那里关 pyboost 会把训练主线程一起拖下水。故先判 MainProcess 直接返回
      （且不置 flag，下次仍会检查）。
    """
    global _CPU_READY
    if _CPU_READY:
        return True
    if _mp.current_process().name == "MainProcess":
        return False

    # ★ 必须最先做：解开 fork 继承来的 tqdm 死锁，否则下面任何 logger.* 都会永久挂起
    _sanitize_logging_after_fork()

    try:
        import msadapter.configs as _msa_cfg
        _msa_cfg.set_pyboost(False)
        _msa_cfg.DEVICE_TARGET = "CPU"
        import msadapter.ops.other as _msa_other
        _msa_other.DEVICE_TARGET = "CPU"
    except Exception:
        pass  # 真 torch 环境没有 msadapter，正常跳过

    try:
        import mindspore
        import msadapter.configs as _c
        # 用裸 os.write 而非 logger：消毒后 logger 已安全，但这条是 worker 的第一声，
        # 走裸写最稳（也不受 handler 级别/过滤影响）。
        _diag(f'worker pid={_mp.current_process().pid} '
              f'device_target={mindspore.get_context("device_target")} '
              f'use_pyboost={_c.use_pyboost()}')
    except Exception:
        pass

    _CPU_READY = True
    return True


WORKER_DROPS_FIELD = "_qwen35_worker_drops"

ENV_MATERIALIZE_FIRST = "QWEN35_MATERIALIZE_FIRST"

_MATERIALIZER_REGISTERED = False


def register_qwen35_materializer_in_this_process(builder, *, where, packer_in_this_process=False):
    '在**本进程**注册 exact builder，让 packer 的 materialize-first 通电。'
    global _MATERIALIZER_REGISTERED
    if _os.environ.get("OMNI_DATALOADER") != "1":
        return False
    if _MATERIALIZER_REGISTERED or builder is None:
        return False
    mode = _os.environ.get(ENV_MATERIALIZE_FIRST, "auto").strip().lower()
    if mode not in ("auto", "worker", "parent"):
        return False
    if where == "parent":
        if mode == "worker":
            return False
        if mode == "auto" and packer_in_this_process and _mp.current_process().name == "MainProcess":
            return False
    native = bool(getattr(builder, "is_qwen35_native", False)) or bool(
        getattr(builder, "use_qwen_omni_tokens", False)
    )
    if not native:
        return False
    try:
        from multimodal_common.dataset.audio.mb_audio_dataset_v3.packer import (
            configure_qwen35_audio_materializer,
        )
        configure_qwen35_audio_materializer(builder)
    except Exception as exc:
        logger.warning(
            "[G050-4] materialize-first 注册失败（退回 pt 老路）: %s: %s",
            type(exc).__name__, exc)
        return False
    _MATERIALIZER_REGISTERED = True
    logger.warning("[G050-4] materialize-first 已在 %s 进程注册 pid=%d mode=%s",
                   where, _os.getpid(), mode)
    return True


def _metadata_of(payload):
    if isinstance(payload, (tuple, list)):
        if len(payload) == 2 and isinstance(payload[1], dict):
            return payload[1]
        if len(payload) == 1:
            return _metadata_of(payload[0])
    return {}


def _receipt_token_of(payload):
    return _metadata_of(payload).get('sample_idx', {}).get('_qwen35_dataset_commit_token')


class BuildThenCollate(Processor):
    """先 build_item、再喂 UnpadCollectProcessor 的组合 Processor（跑在 CPU worker 里）。

    复刻 dataloader_audio.ItemBuilderDataPipe 原来在主进程 cache 线程里做的 build_item，
    只是挪到了 worker 子进程。build 完把载荷从 3 元组归一化回 (key, built) 2 元组，
    交给内部的 UnpadCollectProcessor —— 后者及 datapipe.py 完全不用改。
    """

    def __init__(self, builder, collater, inner=None):
        super().__init__()
        self.builder = builder
        self.fail_fast = bool(getattr(builder, "use_qwen_omni_tokens", False))
        self.inner = inner if inner is not None else UnpadCollectProcessor(collater)
        self._pending_drops = []

    def _seed_worker(self):
        if (_os.environ.get("OMNI_DATALOADER") != "1"
                or _os.environ.get("REPRODUCIBLE", "false").lower() != "true"
                or _mp.current_process().name == "MainProcess"
                or getattr(self, "_rng_pid", None) == _os.getpid()):
            return
        import random
        import numpy as np
        import torch

        # Stable per-rank stream; never seed the training process or use a PID as seed.
        seed = (int(_os.environ.get("MB_DATALOADER_SEED", "0"))
                + int(_os.environ.get("RANK", "0"))) % (2 ** 32)
        random.seed(seed)
        np.random.seed(seed)
        torch.manual_seed(seed)
        self._rng_pid = _os.getpid()

    def _attach_drops(self, out):
        """把攒下的过滤收据挂到即将回父进程的 batch 上（H2）。"""
        if self._pending_drops and isinstance(out, dict):
            out.setdefault(WORKER_DROPS_FIELD, []).extend(self._pending_drops)
            self._pending_drops = []
        return out

    # ---- Processor 协议（datapipe.py:71-75 / 141-143 末尾 flush 也在 worker 里跑）----
    def pop_left(self):
        ensure_cpu_execution_unit()
        self._seed_worker()
        register_qwen35_materializer_in_this_process(self.builder, where="worker")
        out = self.inner.pop_left()
        if out is None and self._pending_drops:
            out = {"_qwen35_control": "filtered"}
        return self._attach_drops(out)

    def __call__(self, sample):
        ensure_cpu_execution_unit()
        self._seed_worker()
        register_qwen35_materializer_in_this_process(self.builder, where="worker")

        # 1) 解包（兼容 2 元组，便于灰度/回滚）
        if isinstance(sample, tuple) and len(sample) == 3:
            key, data, ds_name = sample
        else:
            key, data = sample
            ds_name = None

        # 2) build —— 逐字节复刻 ItemBuilderDataPipe:105-126 的语义
        if self.builder is None or data is None:
            # builder is None -> 透传； data is None -> (key, None)（下游 collator put 静默丢）
            built = data
        else:
            try:
                metadata = _metadata_of(data) if _os.environ.get("OMNI_DATALOADER") == "1" else {}
                built = metadata.get('_qwen35_prebuilt_item')
                if built is None:
                    built = self.builder.build_item(data, ds_name=ds_name)
                if built is None and _os.environ.get("OMNI_DATALOADER") == "1" and _receipt_token_of(data) is not None:
                    raise RuntimeError('native builder returned None after receipt issuance')
            except (_TYPED_FILTER_PASSTHROUGH if _os.environ.get("OMNI_DATALOADER") == "1" else ()) as _filter_error:
                _record_typed_filter(getattr(_filter_error, 'reason', 'unknown'))
                _token = _receipt_token_of(data)
                if _token is not None:
                    self._pending_drops.append({
                        "token": _token,
                        "reason": getattr(_filter_error, 'reason', 'unknown'),
                    })
                built = None
            except Exception:
                # ItemBuilderDataPipe:124-126 的 per-sample 容错：只丢这一条、记日志、不影响后续
                if _os.environ.get("OMNI_DATALOADER") == "1" and _receipt_token_of(data) is not None:
                    return {'_qwen35_control': 'error', '_qwen35_worker_error': traceback.format_exc()}
                logger.error(f'build_item from dataset {ds_name} error:\n{traceback.format_exc()}')
                return None
            # ⚠ 刻意不在这里拦 built is None：
            #   原 ItemBuilderDataPipe:123 `yield (key, res)` 对 build_item 返回 None 也照传，
            #   由 UnpadCollator.put（dataloader_audio.py `if sample is None: return`）静默丢弃，
            #   同时保留「buffer 满时仍触发 pop」的既有攒包节奏（UnpadCollectProcessor.__call__）。
            #   若在这里 return None，datapipe.process:164 会直接 continue、跳过 pop，改变节奏，不等价。

        # 3) collate —— 归一化回 2 元组，UnpadCollectProcessor 零改动
        try:
            return self._attach_drops(self.inner((key, built)))
        except Exception:
            if _os.environ.get("OMNI_DATALOADER") == "1" and _receipt_token_of(data) is not None:
                return {'_qwen35_control': 'error', '_qwen35_worker_error': traceback.format_exc()}
            raise
