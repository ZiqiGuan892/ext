# Copyright 2026 Bytedance Ltd. and/or its affiliates
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""L2: 关掉 FSDP2 的**默认反向预取**——它按静态前向顺序硬猜目标，本模型每 rank 子图不同时必然猜偏。

故障现象
--------
第 1 个训练步的 backward 卡死，16 个 rank 全停在集合通信上（HCCL_EXEC_TIMEOUT
起爆，日志里 ERR02005/ActorDiedError 刷屏）。``coll_probe`` 的逐条对拍（run#78）给出：

  * 图像组(rank 0-11) 与音频组(rank 12-15) 的集合通信序列**逐条相同直到 i=1643**；
  * 在 **i=1644**，图像组多发一条 ``_allgather_base 15239504/952469``（= 一块视觉块，
    15239504 = 952469 × 16，bf16），音频组没有 —— 两组总条数 1648 vs 1647；
  * 该位置在 backward（已出现 ``_reduce_scatter_base``），且**不是** autograd 图重算：
    rank15 同一位置那条 ``508559360/31784960`` 的调用栈是
    ``_fsdp_state.py:292 _pre_backward → _fsdp_param_group.py:493 pre_backward
    → :645 → :663 _prefetch_unshard → :338 unshard``。

机制（torch 自己写明了这是个已知的猜）
--------------------------------------
``torch/distributed/fsdp/_fully_shard/_fsdp_param_group.py:636`` ``_backward_prefetch``::

    # Prefetch naively using the reverse post-forward order, which may
    # have mistargeted prefetches if not all modules used in forward
    # are used in this backward
    target_fsdp_param_group = self.comm_ctx.post_forward_order[curr_index - 1]

它取「前向里上一次被**调用**」的那个 FSDP 单元，把它的 all-gather 提前发出去。而
``post_forward`` 是**每次前向调用都记一笔**——哪怕那次调用没发集合通信（参数仍是
``is_unsharded``，``unshard()`` 直接早退）也照记。于是：两个 rank 只要**实际执行的
子图不同**，``comm_ctx.post_forward_order`` 就不同 ⇒ 同一个模块的预取目标不同
⇒ 其中一组多发一条 all-gather ⇒ 集合通信序列错位 ⇒ HCCL/c10d 按**算子序号**配对，
序号相同类型不同 ⇒ 互相等，永久死锁。

本模型为什么必然踩：图像 rollout 与音频 rollout 落到不同 DP rank（实测 12 图像 /
4 音频），两者前向里 ``visual`` / ``audio_tower`` 的调用序列不同。这是**数据驱动的**，
不是配置错误，也不能靠调 batch 消除。

同一个缺陷在前向也有一份，由 verl 的 ``apply_fsdp2`` 用 ``modules[i+1:i+2]`` 静态表
实现（``verl/utils/fsdp_utils.py:602-613``，其注释同样写着 "Static-graph models only"），
已在 run 脚本里用 ``actor_rollout_ref.actor.fsdp_config.forward_prefetch=false`` 关掉
（关掉后 i=1441 那个分叉消失、进度深了 200 条）。

修法（走公开 API，不打 torch 内部）
-----------------------------------
对模型里每个 FSDP 单元调用 ``set_modules_to_backward_prefetch([self])``：

  1. torch 的 docstring 写明它 "**overrides** the default backward prefetching
     implementation that prefetches the next FSDP module based on the reverse
     post-forward order" ⇒ 猜的那条路径不再执行；
  2. 目标是**自己** ⇒ ``_prefetch_unshard`` 紧跟在 ``pre_backward`` 自己的
     ``unshard()`` + ``wait_for_unshard()`` 之后运行，此时
     ``wait_for_unshard`` 末尾已经 ``self._to_unsharded()``（:403）且
     ``self._all_gather_result = None``（:420）⇒ 命中 ``unshard()`` 开头的
     ``if self.is_unsharded: return``（:306）**不发任何集合通信**。

即语义上等于「不做反向预取」，但走的是公开 API：torch 内部怎么改，最坏情况也只是
对某个单元**多发一次自己的** all-gather（各 rank 对称，不会错位）。代价是失去反向
的 all-gather/compute 重叠——先换正确性，之后若要找回重叠，正确做法是按 rank 实际
用到的单元列表显式设置预取目标，而不是回到按静态顺序猜。

开关
----
``Q36_BACKWARD_PREFETCH``：``off`` = 本补丁接管（self-target）；``on``/``1``/``true``/
``yes``/未设 = 保持 torch 默认行为。**默认不接管**：本包被 import 时所有模型都会走到
这个补丁，不该替别的模型改 FSDP 行为；qwen3.6-whisper 的启动脚本里显式设 ``off``。
``Q36_`` 前缀在 ``verl_omni_ext/trainer/__init__.py`` 的 Ray 运行时 env 白名单里，
所以这个变量能透传到每个 worker（与本包既有的 ``MINICPMO_FSDP2_PIN_MEMORY`` 同一条路）。
"""
import inspect
import logging
import os

from verl_omni_ext._patchkit import idempotent_patch

logger = logging.getLogger(__name__)

_ENV = "Q36_BACKWARD_PREFETCH"

# 打在**调用点**而不是定义处：verl/workers/engine/fsdp/transformer_impl.py:46 是
# ``from verl.utils.fsdp_utils import apply_fsdp2``，:472 用裸名字调用。只改定义处
# （verl.utils.fsdp_utils）不会生效——这正是 L2 的头号静默失效形态（补丁「打上了」
# 但改的不是运行时真正走的那个对象）。
_TARGET_MODULE = "verl.workers.engine.fsdp.transformer_impl"
_TARGET_ATTR = "apply_fsdp2"
_PATCH_NAME = "qwen36_disable_default_backward_prefetch"
_UPSTREAM_SITE = "verl/workers/engine/fsdp/transformer_impl.py:472"
# 目标函数的定义处：断言它仍来自 fsdp_utils，能证明「被 import 的那个名字还是原函数」。
_TARGET_DEFINED_IN = "verl.utils.fsdp_utils"

# 这些取值表示「保持 torch 默认」，其余任何非空取值都表示「本补丁接管」。
_DEFAULT_VALUES = ("on", "1", "true", "yes")


def takeover_enabled() -> bool:
    """True = 本补丁接管反向预取（把预取目标指成自己 = 等价于不预取）。

    未设/空/``on``/``1``/``true``/``yes`` → False（torch 默认行为），
    其余（如 ``off``）→ True。
    """
    raw = (os.environ.get(_ENV) or "").strip().lower()
    return raw != "" and raw not in _DEFAULT_VALUES


def _fsdp_module_type():
    """FSDP2 的 ``FSDPModule`` 混入类；拿不到就返回 None（调用方当空操作处理）。

    回退链与 ``verl/utils/fsdp_utils.py:43-50`` 保持一致：torch>=2.5 从
    ``torch.distributed.fsdp`` 导出，更早在 ``torch.distributed._composable.fsdp``。
    """
    try:
        from torch.distributed.fsdp import FSDPModule
    except ImportError:
        try:
            from torch.distributed._composable.fsdp import FSDPModule
        except ImportError:
            return None
    return FSDPModule


def self_target_backward_prefetch(model, fsdp_module_type=None) -> int:
    """把 ``model`` 里每个 FSDP 单元的反向预取目标指成它自己，返回改到的单元数。

    ``fsdp_module_type`` 可注入：CPU 单测用假的混入类，不必真起分布式。
    """
    if fsdp_module_type is None:
        fsdp_module_type = _fsdp_module_type()
    if fsdp_module_type is None:
        logger.warning(
            "%s: 拿不到 FSDPModule（torch 版本不符），反向预取未被接管——"
            "每 rank 子图不同的模型仍会因默认预取猜偏而死锁。",
            _PATCH_NAME,
        )
        return 0

    changed = 0
    for module in model.modules():
        if not isinstance(module, fsdp_module_type):
            continue
        setter = getattr(module, "set_modules_to_backward_prefetch", None)
        if setter is None:  # torch<2.5 没有这个 API
            continue
        setter([module])
        changed += 1
    return changed


def build_wrapper(original_apply_fsdp2):
    """把 ``apply_fsdp2`` 包一层：原样跑完后接管反向预取。纯函数，便于 CPU 单测。

    前置断言（两条，都是「打上去但改不到东西」的防线）：

      * **签名形状**：必须是 ``(model, fsdp_kwargs, config)``。上游改了参数个数或
        名字，这里立刻响，而不是打上一个拿不到 model 的替身；
      * **定义处**：被 import 进调用点的那个对象必须仍定义在
        ``verl.utils.fsdp_utils``（说明是原函数，不是上游新加的中转包装）。
    """
    try:
        sig = inspect.signature(original_apply_fsdp2)
    except (TypeError, ValueError) as e:
        raise AssertionError(
            f"{_TARGET_MODULE}.{_TARGET_ATTR} 不可内省（{e!r}），无法确认签名形状；拒绝打上。"
        ) from e
    params = list(sig.parameters)
    if params[:3] != ["model", "fsdp_kwargs", "config"]:
        raise AssertionError(
            f"{_TARGET_MODULE}.{_TARGET_ATTR} 的签名形状变了（当前 {sig}）——"
            f"本补丁要在原函数返回后拿到 model 才能接管反向预取，签名不对就会静默失效；"
            f"请更新 {__file__}。"
        )
    defined_in = getattr(original_apply_fsdp2, "__module__", "")
    if defined_in != _TARGET_DEFINED_IN:
        raise AssertionError(
            f"{_TARGET_MODULE}.{_TARGET_ATTR} 现在来自 {defined_in!r} 而不是 "
            f"{_TARGET_DEFINED_IN!r}——上游换了调用点/加了中转包装，本补丁的假设已失效；"
            f"请更新 {__file__}。"
        )

    def _apply_fsdp2(model, fsdp_kwargs, config):
        ret = original_apply_fsdp2(model, fsdp_kwargs, config)
        if not takeover_enabled():
            return ret
        changed = self_target_backward_prefetch(model)
        if changed == 0:
            # 一个 FSDP 单元都没改到、却仍然往前走 = 补丁等于没打。出声，别静默。
            logger.error(
                "[%s] %s 返回后 model 里一个 FSDP 单元都没找到 —— 接管失败，"
                "反向预取仍是 torch 默认的「按静态前向顺序猜」，本模型会死锁。",
                _PATCH_NAME,
                _UPSTREAM_SITE,
            )
        else:
            # logger 与 print 双写：2026-10-12 run#85 实测 —— 本包里另外三个补丁
            # （fsdp_cpu_offload_pin / rollout_sampling）都走 print，它们的行在日志里
            # 都能看到；这一处只走 logger.warning，**worker 侧一行都没出来**，
            # 于是「补丁到底调没调到」只能靠猜（那次是靠 16 rank 集合通信计数完全对齐
            # 1690 条才反推出来的）。同包其它补丁的经验是：证据必须走 print(flush=True)。
            msg = (
                "[%s] 已接管 %d 个 FSDP 单元的反向预取（%s=off）：预取目标指成自身 ⇒ "
                "不再按静态前向顺序猜；代价是失去反向的 all-gather/compute 重叠。"
                % (_PATCH_NAME, changed, _ENV)
            )
            logger.warning("%s", msg)
            print(msg, flush=True)
        return ret

    return _apply_fsdp2


@idempotent_patch(
    name=_PATCH_NAME,
    target_module=_TARGET_MODULE,
    target_attr=_TARGET_ATTR,
    fingerprint="verl>=0.2.0 (fsdp2 引擎), torch>=2.5 (set_modules_to_backward_prefetch)",
    expected_signature=None,
    probe_signature=True,
)
def apply_disable_default_backward_prefetch_patch(original_apply_fsdp2, __patch_signature__=None):
    """替换调用点上的 ``apply_fsdp2``；断言失败会抛出去（strict 模式下启动即退）。"""
    _ = __patch_signature__  # 签名漂移时可在此分支适配
    return build_wrapper(original_apply_fsdp2)
