"""训推一致性诊断：verl rollout_corr 逐 token dump（L2 patch，env 门控）。

``ROLLOUT_CORR_DUMP_DIR`` 非空时包装
``verl.trainer.ppo.rollout_corr_helper.compute_rollout_correction_and_add_to_batch``：
在 rejection mask 修改之前，把整个 batch 的逐 token 训练/引擎 logprob（连同
batch 里携带的 position_ids）落成 JSONL，供离线做「逐 token 误差 vs 位置」分析；
引擎侧配套的 mrope 位置由 ``VLLM_OMNI_MROPE_DUMP_DIR``（见
vllm_omni_worker_patch 的 _patch_50_mrope_position_dump）落盘后对齐 diff。

安装点：本模块由 features.fullduplex.rollout 的 import 链触发，而
verl_omni_ext 在每个 Ray worker 进程（含 TaskRunner driver）激活时都会
import features；ray_trainer.fit 里对目标函数是每个 step 的延迟 import，
所以直接 setattr 模块属性即可生效。CPU-only 环境无 verl 时静默跳过，
遵守 CPU import 契约；dump 过程中任何异常都只打印，不打断训练。
"""

from __future__ import annotations

import json
import logging
import os
import time

logger = logging.getLogger(__name__)

_FLAG = "_verl_omni_ext_rollout_corr_dump"
_TARGET_MODULE = "verl.trainer.ppo.rollout_corr_helper"
_TARGET_FUNC = "compute_rollout_correction_and_add_to_batch"
# v1 trainer（trainer_base.py:66）在模块级 from-import 时就把原函数引用绑进了自己的
# 命名空间，只 setattr 定义模块不生效；实际执行路径是 v1 trainer_base.fit，
# 因此除定义模块外还必须替换每个调用方命名空间里的绑定。只覆盖已加载的模块
# （sys.modules），不主动 import 新模块，避免触发副作用。
_TARGET_CALLER_MODULES = (
    "verl.trainer.ppo.rollout_corr_helper",
    "verl.trainer.ppo.v1.trainer_base",
    "verl.trainer.ppo.ray_trainer",
    "verl.experimental.separation.ray_trainer",
)

_dump_calls = 0


def _dump_token_detail(batch) -> None:
    global _dump_calls
    _dump_calls += 1
    input_ids = batch.batch.get("input_ids", None)
    if input_ids is None:
        return
    old_lp = batch.batch.get("old_log_probs", None)
    roll_lp = batch.batch.get("rollout_log_probs", None)
    mask = batch.batch.get("response_mask", None)
    positions = batch.batch.get("position_ids", None)
    uids = None
    ntb = getattr(batch, "non_tensor_batch", None)
    if ntb is not None and "uid" in ntb:
        uids = ntb["uid"]
    dump_dir = os.environ.get("ROLLOUT_CORR_DUMP_DIR", "").strip()
    os.makedirs(dump_dir, exist_ok=True)
    path = os.path.join(
        dump_dir, "rollout_corr_%d_%d_%04d.jsonl" % (int(time.time()), os.getpid(), _dump_calls)
    )
    meta = {"_meta": True, "n_samples": int(input_ids.shape[0])}
    if positions is not None:
        try:
            if getattr(positions, "is_nested", False):
                try:
                    meta["position_ids"] = {
                        "values": positions.values().detach().cpu().tolist(),
                        "offsets": positions.offsets().detach().cpu().tolist(),
                    }
                except Exception:
                    meta["position_ids"] = [s.detach().cpu().tolist() for s in positions.unbind()]
            else:
                meta["position_ids"] = positions.detach().cpu().tolist()
        except Exception as exc:
            meta["position_ids_error"] = repr(exc)
    with open(path, "w", encoding="utf-8") as f:
        f.write(json.dumps(meta, ensure_ascii=False) + "\n")
        for i in range(input_ids.shape[0]):
            row = {
                "sample_idx": int(i),
                "uid": (str(uids[i]) if uids is not None else None),
            }
            for key, tensor in (
                ("input_ids", input_ids),
                ("response_mask", mask),
                ("old_log_probs", old_lp),
                ("rollout_log_probs", roll_lp),
            ):
                if tensor is not None:
                    row[key] = tensor[i].detach().cpu().tolist()
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
    print("[rollout_corr_dump] wrote %s" % path)


_OFFPOLICY_FUNC = "compute_offpolicy_metrics"


def _caller_site() -> str:
    import inspect

    for finfo in inspect.stack()[2:8]:
        if "rollout_corr_dump" in finfo.filename:
            continue
        return "%s:%d" % (finfo.filename, finfo.lineno)
    return "unknown"


def _dump_offpolicy_tensors(old_log_prob, rollout_log_prob, response_mask, batch=None) -> None:
    """逐 token 训练/引擎 logprob 落盘（compute_offpolicy_metrics 是全路径必经点）。

    这里没有 input_ids/uid/position_ids（那要靠 add_to_batch 包装），但有完整的
    逐 token old/rollout logprob + mask；响应区布局（音频 run/决策 token）可以从
    logprob 数值形态离线辨认（音频 token 概率≈1，决策 token 有真实熵）。
    """
    global _dump_calls
    _dump_calls += 1
    dump_dir = os.environ.get("ROLLOUT_CORR_DUMP_DIR", "").strip()
    os.makedirs(dump_dir, exist_ok=True)
    caller = _caller_site()
    path = os.path.join(
        dump_dir, "offpolicy_%d_%d_%04d.jsonl" % (int(time.time()), os.getpid(), _dump_calls)
    )
    meta = {
        "_meta": True,
        "caller": caller,
        "shape": list(old_log_prob.shape),
        "n_samples": int(old_log_prob.shape[0]),
    }
    with open(path, "w", encoding="utf-8") as f:
        f.write(json.dumps(meta, ensure_ascii=False) + "\n")
        for i in range(old_log_prob.shape[0]):
            m = response_mask[i].detach().bool().cpu()
            row = {
                "sample_idx": int(i),
                "mask": [int(x) for x in m.tolist()],
                "old_log_probs": [float(x) for x in old_log_prob[i].detach().cpu().tolist()],
                "rollout_log_probs": [float(x) for x in rollout_log_prob[i].detach().cpu().tolist()],
            }
            if batch is not None:
                inner = getattr(batch, "batch", batch)
                for key in ("input_ids", "responses", "response_ids", "position_ids"):
                    tensor = inner.get(key) if hasattr(inner, "get") else None
                    if tensor is not None and getattr(tensor, "shape", [0])[0] > i:
                        try:
                            row[key] = tensor[i].detach().cpu().tolist()
                        except Exception as exc:  # noqa: BLE001 - diagnostic only
                            row[key + "_error"] = repr(exc)
            f.write(json.dumps(row) + "\n")
    print("[rollout_corr_dump] offpolicy wrote %s caller=%s" % (path, caller))


def install_rollout_corr_dump_patch() -> bool:
    """ROLLOUT_CORR_DUMP_DIR 非空时安装 dump 包装；无 verl / 已安装返回 False。

    两种时序都要成立：(a) 调用方先 import——替换其命名空间里已绑定的原函数引用；
    (b) 调用方后 import——其 from-import 会从定义模块拿到已 patch 的属性。
    """
    if not os.environ.get("ROLLOUT_CORR_DUMP_DIR", "").strip():
        return False
    import importlib
    import sys

    try:
        helper = importlib.import_module(_TARGET_MODULE)
    except ImportError as exc:
        logger.warning("rollout_corr dump skipped (verl unavailable): %s", exc)
        return False
    original = getattr(helper, _TARGET_FUNC, None)
    if original is None:
        logger.warning("rollout_corr dump skipped: %s.%s not found", _TARGET_MODULE, _TARGET_FUNC)
        return False
    if getattr(original, _FLAG, False):
        return True

    def compute_rollout_correction_and_add_to_batch(batch, rollout_corr_config, *args, **kwargs):
        try:
            _dump_token_detail(batch)
        except Exception as exc:  # 诊断 dump 永不打断训练
            print("[rollout_corr_dump] failed: %r" % (exc,))
        return original(batch, rollout_corr_config, *args, **kwargs)

    setattr(compute_rollout_correction_and_add_to_batch, _FLAG, True)
    setattr(compute_rollout_correction_and_add_to_batch, "__wrapped__", original)

    patched = []
    for mod_name in _TARGET_CALLER_MODULES:
        module = sys.modules.get(mod_name)
        if module is None:
            continue  # 未加载：后续 import 会从定义模块拿到已 patch 的属性
        if getattr(module, _TARGET_FUNC, None) is None:
            continue
        setattr(module, _TARGET_FUNC, compute_rollout_correction_and_add_to_batch)
        patched.append(mod_name)
    if not patched:
        # 理论不会走到：定义模块一定被 import_module 拉起并 patch。
        setattr(helper, _TARGET_FUNC, compute_rollout_correction_and_add_to_batch)
        patched.append(_TARGET_MODULE)

    # compute_offpolicy_metrics 是所有 rollout_corr 指标路径的必经点（内部调用走
    # rollout_corr_helper 的模块全局，setattr 定义模块即可全覆盖）。它只有逐 token
    # 张量、没有 batch，但足以定位第一个分歧 token；caller 打印用于解开「指标到底
    # 从哪条路径算出来」的谜（v1 driver / v0 ray_trainer / actor 侧）。
    offp = getattr(helper, _OFFPOLICY_FUNC, None)
    if offp is not None and not getattr(offp, _FLAG, False):
        original_offpolicy = offp

        def compute_offpolicy_metrics(old_log_prob, rollout_log_prob, response_mask):
            try:
                import inspect

                caller = inspect.currentframe().f_back
                batch = caller.f_locals.get("batch") if caller is not None else None
                _dump_offpolicy_tensors(old_log_prob, rollout_log_prob, response_mask, batch=batch)
            except Exception as exc:  # 诊断 dump 永不打断训练
                print("[rollout_corr_dump] offpolicy dump failed: %r" % (exc,))
            return original_offpolicy(old_log_prob, rollout_log_prob, response_mask)

        setattr(compute_offpolicy_metrics, _FLAG, True)
        setattr(compute_offpolicy_metrics, "__wrapped__", original_offpolicy)
        setattr(helper, _OFFPOLICY_FUNC, compute_offpolicy_metrics)
        patched.append("%s.%s" % (_TARGET_MODULE, _OFFPOLICY_FUNC))
    print("[rollout_corr_dump] patch installed on: %s" % ",".join(patched))
    return True
