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
"""Force FSDP2's ``CPUOffloadPolicy`` to ``pin_memory=False`` on Ascend.

The failure this exists for
---------------------------
16 ranks, one node, first ``loss.backward()`` of the first training step.
13 of the 16 die simultaneously with::

    File ".../torch/distributed/fsdp/_fully_shard/_fsdp_collectives.py", line 625
      new_sharded_grad = new_sharded_grad.to(
    RuntimeError: ... srclen=134217728, dstlen=134217728, kind=2.
    Invalid_Argument_Null_Pointer(EH0002): Argument [dst] must not be null.

``kind=2`` is Device->Host.  ``dst`` is the *host* destination pointer.  So the
host-side allocation backing that copy came back null.

Why it is the pinned pool and not plain RAM
-------------------------------------------
The decisive clue is that the failure is **size-selective**.  Across the 13
tracebacks only two ``srclen`` values ever appear, 134217728 and 67108864 --
2**29 and 2**28 elements at fp32.  Those are exactly the fused MoE expert
shapes, ``[256, 2048, 1024]`` and ``[256, 2048, 512]``.  Every smaller
parameter in the same ``foreach_reduce`` loop -- norms, biases, the attention
projections -- copied out fine.

If async D2H into host memory were simply unsupported here, the *first* and
smallest tensor would have failed.  A failure that only bites the two largest
buffers is an allocator running out of a contiguous region, not an API
contract being violated.

And it is the *pinned* region, not ordinary RAM, because nothing in the log
looks like ordinary RAM exhaustion: no kernel OOM-killer line, no
``DefaultCPUAllocator: can't allocate memory``, no ``MemoryError``.  Pinned
(page-locked) host memory is a separate, much smaller, non-swappable budget,
and its allocator signals exhaustion by handing back a null pointer -- which is
precisely the message above.

Where the pinned memory goes
----------------------------
``verl/workers/engine/fsdp/transformer_impl.py:443`` hardcodes::

    offload_policy = CPUOffloadPolicy(pin_memory=True)

with no config knob, for the actor (``offload_policy=true``) *and* for the ref
worker (the same branch fires on ``forward_only``).  That flag has two effects,
both of which this patch removes:

1. **Init-time pinning of every parameter shard.**
   ``_fsdp_param.py:239``  ``self.pin_memory = offload_to_cpu and
   offload_policy.pin_memory``, then ``:388`` ``padded_sharded_param =
   padded_sharded_param.pin_memory(...)``.  The census printed by
   ``_report_param_census`` measures this checkpoint at **35.95B** parameters,
   so ``35.95e9 / 16 ranks * 4 B`` = ~9 GiB pinned per rank for the fp32 actor,
   times 16 ranks on the node, plus the bf16 ref worker's ~4.5 GiB per rank.
   Order 200 GiB of page-locked host memory before a single gradient exists.

2. **The async D2H itself.**
   ``_fsdp_collectives.py:478``  ``non_blocking = fsdp_param.pin_memory and not
   to_accumulate_grad``.  Note ``to_accumulate_grad`` is ``sharded_param.grad
   is not None``, so ``non_blocking`` is True exactly on the **first**
   micro-batch of the step -- which is why this crashes on step 1 rather than
   drifting into it.  With ``pin_memory=False`` that expression is False, the
   copy becomes synchronous, and the failing path is not taken at all.

Confirmed on hardware
---------------------
Same 16-card launch, same config, this one boolean the only change: step 1
completed end to end (``training/global_step:1``, zero tracebacks) where the
previous run lost 13 of 16 ranks in the first ``loss.backward()``.  The run
reports ``actor/perf/cpu_memory_used_gb: 1709`` against a 2010 GiB node -- so
ordinary host RAM was never the binding constraint, but the page-locked subset
of it was.

torch_npu ships its own FSDP2 patch (``torch_npu/distributed/fsdp/
_add_fsdp_patch.py``) whose ``foreach_reduce`` carries this block **verbatim**
-- line 452 is the same ``non_blocking = fsdp_param.pin_memory and not
to_accumulate_grad``.  So whether or not that patch is installed changes
nothing here; both roads lead to the same line.

What it costs
-------------
Real but modest: the D2H copy of sharded gradients no longer overlaps with the
reduce-scatter stream, so each backward pays serialised copy time.  Correctness
is unaffected -- the same bytes reach the same CPU tensors, and the
``grad_offload_event`` that a non-blocking copy would have recorded exists only
to make the CPU wait for that copy, which a blocking copy has already done.

Scope
-----
Applied from ``verl_omni_ext.models.minicpmo_5_0.__init__`` and
``verl_omni_ext.models.qwen3_6_whisper.__init__`` (two byte-identical copies,
one per pipeline package), so it is scoped to MiniCPM-o / Qwen3.6-whisper runs;
Qwen3.5-MoE and Qwen3-Omni runs import a different pipeline package and keep
stock behaviour.  Set ``MINICPMO_FSDP2_PIN_MEMORY=1`` to restore
``pin_memory=True`` and get the stock crash back.

走 _patchkit 的那一条补丁（2026-10-10 改）
------------------------------------------
本补丁原先自己维护一个 ``_applied`` 布尔，并且 ``except`` 里只 print 一句就
return —— 也就是**全仓唯一没有纳入 ``_patchkit`` 的 L2 补丁**。后果是它从
``VERL_OMNI_EXT_PATCH_STRICT=1`` 的 fail-fast、``assert_patch_consensus()`` 的
多 worker 一致性校验、``verify_patches_alive()`` 的运行时 watchdog 里全部漏掉，
而 whisper 的启动脚本恰恰开着 strict。上游一旦挪走
``transformer_impl.CPUOffloadPolicy``，补丁会静默消失，你只会在第一次
``loss.backward()`` 看到 EH0002 —— 正是「崩在四十分钟后、且没告诉你缺什么」。

现在它走 ``idempotent_patch``，因此：

  - **前置断言**：替换前先确认目标真的接受 ``pin_memory`` 参数。签名里没有
    ``pin_memory`` 就 raise（拒绝打一个永远不会被正确调用的替身），而不是打上
    一个语义已经不对的东西。
  - **strict 覆盖**：``VERL_OMNI_EXT_PATCH_STRICT=1`` 时未打上即 raise。
  - **共识 / watchdog**：进 ``_PATCH_REGISTRY``，被 ``patch_state_line()``、
    ``assert_patch_consensus()``、``verify_patches_alive()`` 覆盖。
  - **位置参数守卫**：替身用 ``Signature.bind_partial`` 调用，上游若改成位置
    参数传 ``pin_memory``，不会走成「静默不生效」，而是要么被正确改写、
    要么直接报错。
  - **返回值**：``apply_...()`` 返回 bool，可直接进启动脚本自检。

一个刻意的不进台账的口子：目标模块**不可导入**时（例如只跑 vLLM 的 worker，
根本不走 FSDP2 引擎），补丁在这里是不适用的，不是失败。这种情况打印一行响亮
的「不适用」后返回 False，**不写 failed 记录** —— 否则 strict 会把一个无关的
worker 判死。真正的失败（模块在、符号没了 / 签名变了 / 替换抛异常）才会进台账。
"""

import importlib
import inspect
import os

from verl_omni_ext._patchkit import idempotent_patch

_ENV = "MINICPMO_FSDP2_PIN_MEMORY"
_TARGET_MODULE = "verl.workers.engine.fsdp.transformer_impl"
_TARGET_ATTR = "CPUOffloadPolicy"
_PATCH_NAME = "fsdp2_cpu_offload_pin_memory"
# 上游写死 True 的那一行（同文件 :454 的 assert 也在同一分支里）
_UPSTREAM_SITE = f"{_TARGET_MODULE}:462"

_disabled_notice_printed = False


@idempotent_patch(
    name=_PATCH_NAME,
    target_module=_TARGET_MODULE,
    target_attr=_TARGET_ATTR,
    fingerprint="verl>=0.2.0 (fsdp2 策略), torch>=2.4",
    expected_signature=None,
    probe_signature=True,
)
def _patch_cpu_offload_policy(original_policy, __patch_signature__=None):
    """把 ``transformer_impl.CPUOffloadPolicy`` 换成强制 ``pin_memory=False`` 的工厂。

    ``original_policy`` 是真正的 ``torch`` CPUOffloadPolicy 类（由装饰器传入）。
    替换的是 **verl 模块命名空间里的那个名字**而不是 torch 上的类，这样
    torch 内部的 ``isinstance(policy, CPUOffloadPolicy)`` 检查照旧成立——交回去的
    仍是一个货真价实的 ``CPUOffloadPolicy``，只是标志位被翻掉了。
    """
    # 前置断言：目标是可调用对象。
    # 签名检查策略（2026-10-19 修）：
    #   - 签名里有 pin_memory → 走 bind_partial 精确改写（原逻辑）
    #   - 签名是 (*args, **kwargs) 形式（上游改过，pin_memory 透传到 kwargs）
    #     → 信任 kwargs 透传，直接 kwargs["pin_memory"]=False（与 minicpmo_5_0 版一致）
    #   - 签名既没有 pin_memory 也不是 **kwargs → 真的改不到，raise
    # 上游 verl 把 CPUOffloadPolicy(pin_memory=True) 改成了 CPUOffloadPolicy(*args, **kwargs)
    # 透传形式，inspect.signature 看不到 pin_memory，但 **kwargs 会接受它。
    # minicpmo_5_0 版的补丁一直用 kwargs["pin_memory"]=False 的简单方式，能工作。
    try:
        sig = inspect.signature(original_policy)
    except (TypeError, ValueError) as e:
        raise AssertionError(
            f"{_TARGET_MODULE}.{_TARGET_ATTR} 不可内省（{e!r}），"
            f"无法确认它接受 pin_memory；拒绝打上。"
        ) from e

    has_pin_memory = "pin_memory" in sig.parameters
    has_var_keyword = any(
        p.kind == inspect.Parameter.VAR_KEYWORD
        for p in sig.parameters.values()
    )

    if not has_pin_memory and not has_var_keyword:
        raise AssertionError(
            f"{_TARGET_MODULE}.{_TARGET_ATTR} 的构造签名里没有 pin_memory，"
            f"也没有 **kwargs 透传（当前 {sig}）——"
            f"上游改过 {_UPSTREAM_SITE} 的写法，本补丁语义已失效；拒绝打上。"
        )

    if has_pin_memory:
        # 精确路径：签名里有 pin_memory，用 bind_partial 改写
        def _cpu_offload_policy_no_pin(*args, **kwargs):
            try:
                bound = sig.bind_partial(*args, **kwargs)
            except TypeError as e:
                raise TypeError(
                    f"{_TARGET_MODULE}.{_TARGET_ATTR} 的调用方式偏离了本补丁的假设"
                    f"（args={args!r}, kwargs={kwargs!r}）：{e}。"
                    f"拒绝静默放行 pin_memory=True，请更新 "
                    f"{__file__} 里的本补丁。"
                ) from e
            bound.arguments["pin_memory"] = False
            return original_policy(*bound.args, **bound.kwargs)
    else:
        # kwargs 透传路径：签名是 (*args, **kwargs)，pin_memory 通过 kwargs 透传
        # （与 minicpmo_5_0 版 fsdp_cpu_offload_pin.py 的实现一致）
        def _cpu_offload_policy_no_pin(*args, **kwargs):
            kwargs["pin_memory"] = False
            return original_policy(*args, **kwargs)

    # 保留类身份，方便有人从 verl 命名空间摸到类型（旧行为）。
    _cpu_offload_policy_no_pin.cls = original_policy

    _mode = "bind_partial" if has_pin_memory else "kwargs_passthrough"
    print(
        "[verl-omni] Patched FSDP2 CPUOffloadPolicy -> pin_memory=False for actor and ref "
        f"(hardcoded True at {_UPSTREAM_SITE}). Drops the node-wide page-locked host "
        "memory reservation and makes the sharded-gradient D2H copy in foreach_reduce "
        f"synchronous. Set {_ENV}=1 to restore stock behaviour. "
        f"[patchkit name={_PATCH_NAME} sig={__patch_signature__} mode={_mode}]",
        flush=True,
    )
    return _cpu_offload_policy_no_pin


def apply_fsdp2_cpu_offload_pin_memory_patch() -> bool:
    """安装补丁。返回 True=本次打上了，False=关掉了/此处不适用。

    幂等（走 _patchkit），在 ``_PATCH_REGISTRY`` 里留一条记录供启动脚本自检。
    ``MINICPMO_FSDP2_PIN_MEMORY=1`` 时人为保留上游行为，不注册（那是「明确不要
    这个补丁」，不是「补丁失败」）。

    导入顺序的说明：``OmniModelConfig.__post_init__`` 经注册表解析适配器时会
    import 本包，这发生在 ``_build_module``（乃至 ``_build_fsdp_module``，
    也就是 :462 那行所在）之前。所以调用点放在包 import 期是够早的。
    """
    global _disabled_notice_printed
    if os.environ.get(_ENV, "0") == "1":
        if not _disabled_notice_printed:
            _disabled_notice_printed = True
            print(
                f"[verl-omni] {_ENV}=1：保留上游 CPUOffloadPolicy(pin_memory=True)"
                f"（{_UPSTREAM_SITE}）。本补丁不注册、不进 strict 台账——这是明确"
                "要求的原样行为，不是失败。",
                flush=True,
            )
        return False

    # 目标模块不可导入 = 这个 worker 不走 FSDP2 引擎，补丁在此地不适用。
    # 刻意不让它进 strict 台账：否则会拿一个无关的 worker 把整个启动判死。
    try:
        importlib.import_module(_TARGET_MODULE)
    except Exception as e:  # noqa: BLE001
        print(
            f"[verl-omni] FSDP2 pin 补丁在此处不适用：{_TARGET_MODULE} 不可导入"
            f"（{e!r}）。该 worker 不建 FSDP2 模块，补丁无关，不算失败。",
            flush=True,
        )
        return False

    applied = _patch_cpu_offload_policy()
    if not applied:
        # 走到这里 = 模块在、但符号没了 / 签名变了 / 替换抛异常。
        # strict 模式下装饰器已经 raise（到不了这行）；非 strict 下补一行，
        # 免得「补丁静默没打上」只在第一次 backward 才显形。
        print(
            f"[verl-omni] Could not patch FSDP2 CPUOffloadPolicy in {_TARGET_MODULE} "
            f"— 本补丁没打上，backward 仍可能踩上游 {_UPSTREAM_SITE} 的 "
            f"pin_memory=True 崩溃路径。检查 _patchkit 的 failed 记录里的 reason。",
            flush=True,
        )
    return applied


def report_host_memory(tag):
    """Print the node's host-memory counters, including the pinned total.

    ``Mlocked`` in ``/proc/meminfo`` is the page-locked total for the whole
    node, which is the number this patch exists to reduce and the one number no
    part of the training log otherwise reports.  Printed rather than logged:
    ``logger.info`` from inside a Ray worker does not reach the driver's output
    on this stack -- proven twice now, most recently by the forward adapter's
    first-call line being absent from an entire 4968-line run.
    """
    wanted = ("MemTotal", "MemAvailable", "Mlocked", "Cached", "SwapTotal", "SwapFree")
    try:
        with open("/proc/meminfo") as fh:
            fields = dict(
                (parts[0].rstrip(":"), parts[1] + " " + (parts[2] if len(parts) > 2 else ""))
                for parts in (line.split() for line in fh)
                if parts and parts[0].rstrip(":") in wanted
            )
    except OSError as e:
        print(f"[verl-omni] host memory ({tag}): unavailable, {e!r}", flush=True)
        return

    rendered = " ".join(f"{k}={fields.get(k, '?').strip()}" for k in wanted)
    print(f"[verl-omni] host memory ({tag}, rank {os.environ.get('RANK', '?')}): {rendered}", flush=True)
