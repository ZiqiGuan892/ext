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
"""Forward-signature adapter for Qwen3.6-35B-A3B-whisper thinker training.

与新模型差异（vs MiniCPM-o 5.0）
------------------------------
MiniCPM-o 5.0 的 forward 签名是 ``MiniCPMO.forward(self, data, **kwargs)`` ——
MiniCPM-V/o family 的 single positional dict 约定，与 verl 的 keyword-only 调
用约定不兼容，需要 ``build_minicpmo_forward_adapter`` 重写 forward。

新模型 Qwen3.6-35B-A3B-whisper-0814-rl 的 forward 签名已是标准 transformers
风格：
    forward(self, input_ids, attention_mask, position_ids, **kwargs)

这与 verl 的 keyword-only 调用约定
(``transformer_impl.py:1526: raw_output = self.module(**model_inputs, use_cache=False)``)
直接兼容，**无需重写 forward**。

但仍需安装 NPU 必需 patches：
  0. ``patch_rank_uniform_tower_unshard``：**每个 rank 都执行同样次数的
     all-gather**。见下方长注释 —— 这是 ``qwen36_whisper_full.log`` 里那次
     18 分钟挂死 + ``Communication_Error_Timeout(EI0002)`` 的直接原因。
     必须排在 1/2 之前注册（诊断顺序：先看每个 rank 有没有带图/带音频）。
  1. ``patch_visual_fsdp_unshard``：``model.visual`` 的 ``nn.Embedding`` 子模块
     被 verl FSDP2 单独 wrap，forward 直接读 ``.weight`` 时 DTensor 不解。
     与旧模型 ``patch_audio_encoder_fsdp_unshard`` 同症同方，仅目标改名
     （``apm`` → ``model.visual``）。
  2. ``patch_audio_encoder_fsdp_unshard``：``model.audio_encoder`` 同症。
  3. ``patch_precomputed_embeddings``（可选，**默认关**）：需要
     ``MINICPMO_USE_PRECOMPUTE=1`` 且 ``MINICPMO_EMBED_CACHE_DIR`` 指向存在的目录
     才启用，届时冻结 encoder 并 patch ``get_audio_embedding``/``get_vision_embedding``。

See memory:
  - feedback_fsdp2_npu_model_cpu_nondeterministic.md (unshard hook 不能跳过)
  - feedback_precompute_cache_miss_fatal.md (cache miss FATAL)
  - feedback_precompute_all_modalities.md (所有 frozen encoder 都要 precompute)
  - feedback_npu_rope_backward_broadcast.md (RoPE 修复)
"""

import logging
import os
import time

import torch

logger = logging.getLogger(__name__)

_FORWARD_FLAG = "_verl_omni_qwen36_whisper_forward_adapter"

# Marks the module as already having the visual encoder FSDP unshard hook installed
_VISUAL_UNSHARD_FLAG = "_verl_omni_qwen36_visual_fsdp_unshard_hook"
# Marks the module as already having the audio encoder FSDP unshard hook installed
_AUDIO_UNSHARD_FLAG = "_verl_omni_qwen36_audio_fsdp_unshard_hook"

_MM_TRACE = os.environ.get("MINICPMO_MM_TRACE", "0") == "1"
_MM_TRACE_FIRST_N = int(os.environ.get("MINICPMO_MM_TRACE_FIRST_N", "8"))

# ---- 每次 forward 的耗时指纹（默认关，``MINICPMO_MM_TIMING=1`` 开）---------
# 为什么要有这个：2026-10-10 run#8 训练第 1 步卡死，形态是「无图的 rank 12~15
# 先跑完前向、在某个集合点上等 10 分钟，torch_npu 看门狗开枪」，而带图的 rank
# 0~11 十分钟里一行都没打。两种解释在日志上长得一模一样：
#   a) 图像 rank 在视觉塔里真的慢（10240 patch × fp32 × eager attention 的 O(n²)）；
#   b) 集合通信次数/顺序不一致（真死锁）。
# 分辨率再高也只是一次乘法，靠推理分不出来 —— 所以直接把「每个 rank、每次 forward
# 花了多少秒、这批有多少 patch」打出来。a) 会看到图像 rank total=几百秒，
# b) 会看到各 rank total 都很小（死锁发生在 forward 之外）。
#
# 打印规则：前 ``MINICPMO_MM_TIMING_FIRST_N`` 次都打，之后**只有超过
# ``MINICPMO_MM_TIMING_SLOW_SEC`` 秒的才打** —— 正常 step 不该每轮刷一屏，
# 而「慢到能把集合通信拖超时」的那几次必须留下证据。
_MM_TIMING = os.environ.get("MINICPMO_MM_TIMING", "0") == "1"
_MM_TIMING_FIRST_N = int(os.environ.get("MINICPMO_MM_TIMING_FIRST_N", "8"))
_MM_TIMING_SLOW_SEC = float(os.environ.get("MINICPMO_MM_TIMING_SLOW_SEC", "60"))
# 相位行的心跳：exit 只在「前 N 次或超过 SLOW 秒」时打，于是卡死的那一次
# **必然没有 exit**，能不能看见它只能靠 enter 行还在不在。只打前 8 次的话，
# 第 20 次卡死就什么也留不下 —— 所以每 ``EVERY`` 次补一行 enter（默认 20，
# 一次 step 十几帧的量级，等于每步一行）。
_MM_TIMING_EVERY = int(os.environ.get("MINICPMO_MM_TIMING_EVERY", "20"))

# pre-hook 压栈、post-hook 出栈（每个进程一份；forward 正常不会嵌套）
_FWD_TIMING_STACK = []

_MM_FORWARD_CALL_COUNT = 0

# 新模型视觉塔嵌套在 model.visual（与旧模型 vpm 不同）
_VISUAL_ATTR_CANDIDATES = (
    ("model", "visual"),  # 新模型首选：module.model.visual
    ("visual",),          # fallback: module.visual
    ("vpm",),              # 兼容旧模型
    ("vision_tower",),
    ("vision_model",),
)

# 新模型音频塔嵌套在 model.audio_encoder（与旧模型 apm 不同）
_AUDIO_ATTR_CANDIDATES = (
    ("model", "audio_encoder"),  # 新模型首选
    ("apm",),                     # 兼容旧模型
    ("audio_encoder",),
    ("audio_model",),
)

# 新模型音频投影嵌套在 model.audio_projection（与旧模型 audio_projection_layer 不同）
_AUDIO_PROJ_ATTR_CANDIDATES = (
    ("model", "audio_projection"),
    ("audio_projection_layer",),
    ("audio_projection",),
)


def _dist_rank():
    """Global rank, or -1 when torch.distributed is not up yet."""
    try:
        if torch.distributed.is_available() and torch.distributed.is_initialized():
            return torch.distributed.get_rank()
    except Exception:
        pass
    return -1


def _resolve_submodule(module, candidate_paths):
    """Resolve a nested submodule by trying each candidate path tuple.

    新模型模块路径嵌套：``module.model.visual`` / ``module.model.audio_encoder`` /
    ``module.model.audio_projection`` / ``module.model.language_model``。
    旧模型直接挂在 ``module.vpm`` / ``module.apm``。
    返回 ``(attr_path_tuple, submodule)`` 或 ``(None, None)``。
    """
    for path in candidate_paths:
        sub = module
        ok = True
        for attr in path:
            sub = getattr(sub, attr, None)
            if sub is None or not hasattr(sub, "forward"):
                ok = False
                break
        if ok:
            return path, sub
    return None, None


def _unshard_pre_hook_factory(label, call_counter_holder):
    """Factory for the FSDP unshard pre-hook, parameterized by label.

    逻辑与 MiniCPM-o 5.0 的 ``_apm_unshard_pre_hook`` 完全一致，仅日志 label 与
    flag 名不同。同一个 hook 用于 visual 与 audio encoder：sorted modules →
    callable(unshard) → unshard() each.
    """
    def _hook(module, args):
        call_counter_holder[0] += 1
        call_no = call_counter_holder[0]

        targets = sorted(
            (
                (_name, child)
                for _name, child in module.named_modules()
                if callable(getattr(child, "unshard", None))
            ),
            key=lambda name_child: name_child[0],
        )

        unsharded, failed = [], []
        for _name, child in targets:
            try:
                child.unshard()
                unsharded.append(_name)
            except Exception as exc:
                failed.append(f"{_name}: {type(exc).__name__}: {exc}")

        if failed or call_no <= _MM_TRACE_FIRST_N or _MM_TRACE:
            print(
                f"[verl-omni] {label} unshard rank={_dist_rank()} call={call_no} "
                f"n={len(unsharded)}/{len(targets)} failed={failed or '(none)'}",
                flush=True,
            )

    return _hook


_VISUAL_UNSHARD_COUNTER = [0]
_AUDIO_UNSHARD_COUNTER = [0]

# Marks the module as already having the rank-uniform tower unshard hooks installed
_UNIFORM_UNSHARD_FLAG = "_verl_omni_qwen36_rank_uniform_unshard_hooks"
# 顶层 pre-hook 跑过多少次（每个 rank 一份计数，跨 rank 对比即知是否同步）
_UNIFORM_UNSHARD_COUNTER = [0]


# =============================================================================
# 0. rank-invariant 的模态塔 unshard（qwen36_whisper_full.log 挂死的直接修复）
# =============================================================================
#
# 症状（qwen36_whisper_full.log，2026-10-10 18:50:13 → 19:08:29）：
#   18:50:13 之后整整 18 分钟没有任何日志，然后
#   `Communication_Error_Timeout(EI0002)` on `AllGather_group_name_0`，
#   "vector core timeout" / aivec error → c10d_npu Watchdog SIGABRT →
#   `RayTaskError(ActorDiedError)`（verl/trainer/ppo/v1/trainer_base.py:600
#   `_step_once` → `_compute_old_log_prob` → `actor_rollout_wg.compute_log_prob`）。
#
# 证据（每条都是可复算的）：
#   · 只有 rank 0..11 打印了 `visual unshard rank=N call=1 n=28/28`，
#     rank 12..15 一条也没有 —— 它们这一微批不带图，于是**根本没有进视觉塔**，
#     那 28 个 FSDP 子单元的 all-gather 一次都没发。
#   · 同一批里 rank 0..11 的 `_normalize_pixel_values_hook` 打了 24 行
#     （12 rank × 2 行，`pixel_values is list`），rank 12..15 同样一条都没有。
#   · 报错的名字就是 `AllGather_group_name_0` —— 有人在等 all-gather，
#     另一部分 rank 已经在跑后面的 forward 了。
#
# 为什么原设计的 hook 位置不够：
#   `patch_visual_fsdp_unshard` 把 hook 挂在 `model.visual` 上。塔的 forward
#   只在「这一微批带图」的 rank 上被调用，所以 hook 本身也是**按 rank 条件
#   执行**的。每个 `unshard()` 都是一次 all-gather，于是 rank 之间 all-gather
#   次数不等 —— 这正是 ``minicpmo_5_0/forward.py`` 里写下的那条判据
#   （"Ranks then disagree on how many collectives to issue and the group
#   deadlocks with no error on any rank"）。旧模型没炸只是运气：它的每一批
#   恰好都带图。Qwen3.6 这个 mix 数据集里 4/16 的 rank 是纯文本/纯音频。
#
# 修复：把 unshard 从「塔自己的 pre-hook」提到**顶层 module 的 pre-hook**，
# 顶层 forward 在每个 rank 上都会跑，于是模态塔的 all-gather 次数与模态
# 是否出现**无关**。
#
# 同时必须解决第二个状态问题：FSDP2 的 `reshard_after_forward=True` 意味着
# 「这轮跑过塔」的 rank 在塔 forward 之后会 reshard，而「没跑塔」的 rank
# 参数还停在 unsharded —— 下一轮如果只调 `unshard()`，前者会真发 all-gather、
# 后者是 no-op，**按 rank 数还是不等，第二次照样死**。
#   所以这里对**冻结**塔统一做 `reshard()` → `unshard()`：
#   `reshard()` 是纯本地释放（无集合通信），把两边拉回同一个起点，
#   随后的 `unshard()` 就必然在每个 rank 上都是真的 all-gather。
#   再配一个 post-hook 在 forward 结束后统一 `reshard()`，让每个 rank 离开
#   forward 时的状态也一致，顺带把没用到塔的 rank 的内存还回去。
#
# 只对**冻结**塔这么做（`requires_grad` 全 False）：可训练参数的状态机归
# FSDP2 自己管（pre-backward 的语义不是这里能替的），强行 reshard 会把
# backward 需要的 unsharded 参数释放掉。本模型 `Visual=FREEZE, Audio=FREEZE`
# 是默认（见 thinker_adapter 的 `_configure_multimodal_encoders`），
# 真要开 `MINICPMO_TUNE_VISION/AUDIO=1` 时本 hook 自动退化成纯 unshard。
#
# 为什么 unshard 提到顶层不会白花钱：目标列表来自 `named_modules()`，结构在
# rank 间一致，按 dotted name 排序后**每轮、每个 rank 的 all-gather 顺序与
# 次数完全相同**；代价是不带图的 rank 也会把 446.6M+313.5M 的塔参数 gather
# 一次（fp32 约 3GB，且只在 forward 期间驻留）。用这点内存换掉一个 18 分钟
# 后必炸的死锁是划算的。


def _modality_present(value):
    """这个微批里该模态是否真的非空（None / 空 list / 空 tensor 都算不在）。"""
    if value is None:
        return False
    if isinstance(value, torch.Tensor):
        return value.numel() > 0
    if isinstance(value, (list, tuple)):
        return any(_modality_present(v) for v in value)
    return True


def _mm_size(value):
    """这批模态数据的规模行数：tensor 取第 0 维，list/tuple 求和。

    视觉侧就是 pixel_values 的行数（= patch 数），音频侧是帧数。**只用于日志**，
    所以拿不准时返回 0 而不是抛异常 —— 诊断代码不许把训练搞挂。
    """
    if value is None:
        return 0
    if isinstance(value, torch.Tensor):
        return int(value.shape[0]) if value.dim() > 0 else int(value.numel())
    if isinstance(value, (list, tuple)):
        return sum(_mm_size(v) for v in value)
    return 0


def _fwd_timing_line(rank, call_no, has_image, has_audio, n_pixels, n_audio, unshard_s, total_s):
    """一行耗时指纹。字段跨 rank 对比即可判「慢」还是「死锁」。"""
    return (
        f"[verl-omni] fwd-timing rank={rank} call={call_no} "
        f"image={int(has_image)} audio={int(has_audio)} "
        f"pixels={n_pixels} audio_frames={n_audio} "
        f"unshard={unshard_s:.1f}s total={total_s:.1f}s"
    )


def _fwd_enter_line(rank, call_no, has_image, has_audio, n_pixels, n_audio, entered_at):
    """进入 forward 的那一行（pre-hook 打，带墙钟时间）。

    为什么需要它：``fwd-timing`` 是 post-hook 打的，**卡在 forward 里面**的那
    一轮永远打不出来 —— run#8/run#9 训练第 1 步就是这样：图像 rank 进去后
    600s 只字未出，只能靠「无图 rank 在 ALLREDUCE 等超时」反推。有了入场行，
    「谁进去了、带着多大的图、什么时刻」当场可见：
      · 所有 rank 都进了场、图像 rank 的大小明显更大 → 真在算（假设 a）；
      · 有的 rank 根本没进场 / 进场规模一样却全都不出 → 集合通信次数不一致（b）。
    墙钟时间用 ``time.strftime`` 而不是耗时，是为了跨日志对时间轴（HCCL 超时
    那行自带时间戳）。
    """
    stamp = time.strftime("%H:%M:%S", time.localtime(entered_at)) + f".{int(entered_at % 1 * 1000):03d}"
    return (
        f"[verl-omni] fwd-enter rank={rank} call={call_no} t={stamp} "
        f"image={int(has_image)} audio={int(has_audio)} "
        f"pixels={n_pixels} audio_frames={n_audio}"
    )


# ---- 模态分段相位轨迹（同属 MINICPMO_MM_TIMING）-----------------------------
# 为什么还要这一段：``fwd-enter`` 只回答「谁进了 forward」，run#9（2026-10-10
# 22:52:49 → 23:02:53）的日志里图像 rank 和无图 rank **都进了场**，然后全场静默，
# 600s 后 4 个纯音频 rank 报 `ALLREDUCE seq_num 2874 dispatch timeout`。
# 「进了场」之后还有三段路，日志上一个字都没有：
#     ① 视觉塔 / 音频塔内部（真算 vs 塔内等待）
#     ② 塔出口 → LLM 入口（特征往 input_ids 上 scatter）
#     ③ LLM 主体（MoE 的 all-reduce / all-to-all 都在这里）
# 于是给这四段各挂一对 pre/post hook，各自打 entering/exiting 两行：
#     · 图像 rank 只有 `phase=visual event=enter`、没有 exit → 卡在塔里（假设 a）
#     · 图像 rank 有 `visual event=exit`、四个 audio rank 有 `llm event=enter`
#       却都没有 exit → 塔下面的 LLM 集合通信错位（假设 b）
# 代价：纯本地打印，不碰通信次数与顺序（有测试守着）。
_MM_PHASE_FLAG = "_verl_omni_qwen36_mm_phase_trace"
_MM_PHASE_ATTRS = (
    ("visual", _VISUAL_ATTR_CANDIDATES),
    ("audio", _AUDIO_ATTR_CANDIDATES),
    ("audio_proj", _AUDIO_PROJ_ATTR_CANDIDATES),
    # LLM 主体：`get_placeholder_mask` 之后的 language_model。三个候选是因为
    # 不同 transformers 版本嵌套层数不同（``model.language_model`` vs
    # ``model.model.language_model``）；解析不到就打一行说清楚，不静默跳过。
    ("llm", (
        ("model", "language_model"),
        ("model", "model", "language_model"),
        ("language_model",),
    )),
)
_MM_PHASE_COUNTERS: dict = {}
_MM_PHASE_ENTER: dict = {}


def _phase_wall_stamp(now):
    return time.strftime("%H:%M:%S", time.localtime(now)) + f".{int(now % 1 * 1000):03d}"


def _phase_size(args, kwargs):
    """这一段的输入规模，**仅用于日志**：认识就报数，不认识报 0，绝不抛。"""
    try:
        for key in ("pixel_values", "input_features", "input_ids"):
            if isinstance(kwargs, dict) and key in kwargs:
                return _mm_size(kwargs[key])
        if args:
            return _mm_size(args[0])
    except Exception:
        return 0
    return 0


def _mm_phase_hook_factory(label, counter):
    """一对 hook：进门打 enter（带墙钟），出门打 exit（带耗时）。

    和 ``fwd-timing`` 同一套打印规则（前 N 次 + 超过 SLOW 秒的那次），
    所以正常 step 不会因为诊断代码多刷屏。
    """

    def _pre(mod, args, kwargs=None):
        try:
            if kwargs is None:
                kwargs = {}
            counter[0] += 1
            call_no = counter[0]
            now = time.time()
            _MM_PHASE_ENTER[label] = (call_no, now, time.monotonic())
            _note_progress()   # 心跳：这段正在往前走（见 _LAST_PROGRESS）
            if call_no <= _MM_TIMING_FIRST_N or (
                _MM_TIMING_EVERY > 0 and call_no % _MM_TIMING_EVERY == 0
            ):
                print(
                    f"[verl-omni] mm-phase rank={_dist_rank()} phase={label} event=enter "
                    f"call={call_no} t={_phase_wall_stamp(now)} n={_phase_size(args, kwargs)}",
                    flush=True,
                )
        except Exception as exc:  # 诊断代码不许把训练搞挂
            print(f"[verl-omni] mm-phase {label} entry trace failed: {type(exc).__name__}: {exc}", flush=True)
        return None

    # with_kwargs=True 时 torch 的调用约定是 ``hook(module, args, kwargs, output)``，
    # 顺序写错不会报错（我们只用到 label 和耗时），但会让人误读 —— 写对。
    def _post(mod, args, kwargs=None, output=None):
        try:
            entered = _MM_PHASE_ENTER.pop(label, None)
            if entered is None:
                return None
            call_no, now, t_mono = entered
            _note_progress()   # 心跳：这一段回来了
            dt = time.monotonic() - t_mono
            if call_no <= _MM_TIMING_FIRST_N or dt >= _MM_TIMING_SLOW_SEC:
                print(
                    f"[verl-omni] mm-phase rank={_dist_rank()} phase={label} event=exit "
                    f"call={call_no} dt={dt:.1f}s t={_phase_wall_stamp(now + dt)}",
                    flush=True,
                )
        except Exception as exc:
            print(f"[verl-omni] mm-phase {label} exit trace failed: {type(exc).__name__}: {exc}", flush=True)
        return None

    return _pre, _post


# ---- 卡死时把 Python 调用栈打出来（Q36_STALL_DUMP_SEC）-----------------------
# 为什么必须有：run#8/run#9 的挂死只有「谁在等集合通信」这一层证据，没有**栈**——
# 本机 py-spy 对 ray worker 是 EPERM（``pyspy dump`` 拿不到别人进程），而
# worker 在 172.16.6.254 上，本地连进程都看不见。于是唯一可行的是让进程
# **自己**把栈打出来：forward 里挂一个守护线程，只要「进 forward 超过 N 秒还没
# 出来」就用 ``faulthandler`` 把全部线程的 Python 栈（含 C 调用所在的 Python
# 帧）dump 到 stderr —— ray 会把 worker 的 stderr 汇到 driver 日志里，于是
# 「卡在哪一行」当场可见：``nested_tensor_from_jagged`` / HCCL wait / 视觉塔算子。
# 只 dump 前 C 次（默认 3，间隔越长越省），进程不会被它拖慢或搞挂。
_STALL_DUMP_SEC = float(
    os.environ.get("Q36_STALL_DUMP_SEC", "180" if _MM_TIMING else "0")
)
_STALL_DUMP_POLL_SEC = float(os.environ.get("Q36_STALL_DUMP_POLL_SEC", "5"))
_STALL_DUMP_MAX = int(os.environ.get("Q36_STALL_DUMP_MAX", "3"))
_STALL_DUMP_FLAG = "_verl_omni_qwen36_stall_dump_watchdog"

# forward 是否在飞行中（monotonic 起点；<=0 表示不在）。每个 rank 一个进程。
_FWD_INFLIGHT_SINCE = [0.0]
_STALL_DUMP_COUNT = [0]
_STALL_WATCHDOG_STOP = [False]

# 「本进程最后一次有进展」的心跳（monotonic；<=0 = 还没有参照点）。只用于 banner：
# dump 时告诉你「是整机静默、还是只有我这个进程静默」。
_LAST_PROGRESS = [0.0]

# 第二个窗口（整机静默）的判据 —— 走**共享日志文件的 mtime**，不走本进程计时。
#
# 为什么不能用「本进程多久没打诊断行」：run#10 的墙钟时间轴实测，actor 侧在
# 「权重同步 + 生成等待」那 19 分钟里**一个诊断行都不会打**（那一轮 actor 的
# forward 只出现在 23:37:11→23:37:26 这 15 秒里）。按进程计时就会在每一天的
# 生成等待期误报 3 次、把 ``_STALL_DUMP_MAX`` 的配额用光，等真卡死时反而没得快照
# —— 比没有还糟。整机静默则只有在**真卡死**时才会出现：生成中 rollout/judge
# 一直在打行，日志 mtime 一直是新的。
#
# ``Q36_STALL_DUMP_LOG`` 由启动脚本给出（launch.sh 知道日志路径）；读不到这个文件
# 就**不猜**：整机静默这一路整个关掉，并在安装时打一行说明（见 patch 函数）——
# 静默降级是这个仓反复栽的坑，宁可关掉也要说出来。
_STALL_DUMP_LOG = os.environ.get("Q36_STALL_DUMP_LOG", "")
_STALL_DUMP_IDLE_SEC = float(
    os.environ.get("Q36_STALL_DUMP_IDLE_SEC", "300" if (_MM_TIMING and _STALL_DUMP_LOG) else "0")
)
# 上一次整机静默快照时的日志 mtime：同一个静默期只打一份快照（mtime 前进才算新的一段）。
_IDLE_DUMP_MTIME = [0.0]

# 整机静默判据触发时落下的**标记文件**后缀（``<共享日志>.stalled``）。
#
# 为什么必须有它：这份 STALL 快照自己就写进那个共享日志（faulthandler 直接 write(2)
# 到 stderr，ray 汇到 driver 日志，启动脚本又 tee 进同一个文件）。于是快照每
# ``_STALL_DUMP_IDLE_SEC`` 秒把日志 mtime 顶新一次 —— 启动脚本那条「日志静默超过 N 秒
# 就判死」的判据因此**在结构上不可能触发**：只要 N 大于这个心跳间隔，静默时钟每
# 300s 就被重置，永远差一口气，卡死一轮要一直等到总时长保险丝（7200s），32 卡白占两小时。
# run#11 实测如此：23:56:41 起跑、00:13:40 卡死、到 00:45 判死分支一次也没响。
#
# 这正是本仓 §四 反复讲的那件事：**判据本身比被测对象更容易悄悄失效**（先是 torch_npu
# 的 600s 心跳把 900s 判死线顶掉，改到 420s 之后，快照的 300s 心跳又把它顶掉了）。
# 与其让启动脚本从会被污染的 mtime 反推，不如把包内**已经量过**的那个判断直接交给它：
# 触发即落标记文件。启动脚本只看「标记文件是不是本轮起的」。
_STALL_MARKER_SUFFIX = ".stalled"


def _note_progress(now=None):
    """记一次「进展」。只写一个 float，**绝不**抛异常、**绝不**发集合通信。"""
    _LAST_PROGRESS[0] = time.monotonic() if now is None else now


def _stall_dump_due(inflight_since, now, wait_sec, dumped, max_dumps):
    """该不该 dump（forward 在飞行中这一路）：超时、且还没 dump 够次数。

    纯函数，单独测 —— 线程里的判据错一次就是「整晚没有栈」。
    """
    if inflight_since <= 0.0:
        return False
    if wait_sec <= 0.0:
        return False
    if dumped >= max_dumps:
        return False
    return (now - inflight_since) >= wait_sec


def _log_idle(log_path, now):
    """共享日志「多久没被写过」+ 它的 mtime。读不到 → ``(None, None)``（不猜）。"""
    try:
        st = os.stat(log_path)
    except OSError:
        return None, None
    return max(0.0, now - st.st_mtime), st.st_mtime


def _stall_idle_due(idle_sec, mtime, wait_sec, dumped, last_mtime, max_dumps):
    """该不该 dump（整机静默这一路）。纯函数，五条都单独测过。

    ``idle_sec/mtime`` 为 None = 日志读不到 → 不 dump（判据不可用时不猜）。
    ``mtime <= last_mtime`` = 这一段静默已经打过快照了 → 不重复（否则 5 秒内
    就把 ``_STALL_DUMP_MAX`` 次的配额刷完，快照会挤在一起，反而看不出「卡了多久」）。
    """
    if idle_sec is None or mtime is None:
        return False
    if wait_sec <= 0.0:
        return False
    if dumped >= max_dumps:
        return False
    return idle_sec >= wait_sec and mtime > last_mtime


def _stall_dump_line(rank, waited, phases, idle_sec=None, process_sec=None):
    """banner：卡了多久 + 每个「进了没出来」的相位卡了多久。

    ``idle_sec is None`` = 「forward 在飞」那一路（``waited`` = forward 已跑多久）；
    给了 ``idle_sec`` = 「整机静默」那一路（``waited`` = 日志静默多久，
    ``process_sec`` = 本进程距上次进展多久 —— 两者差得远说明是"别的进程还在写、
    只有我停了"）。

    两路都用 ``STALL-DUMP rank=`` 起头：启动脚本与驱动的 grep 只认这一个前缀，
    换了写法就等于又造一条「装了却没人看见」的通道。到底是哪一路由 ``窗口=``
    字段说清，不靠读者猜。
    """
    parts = []
    for label, (_call, _wall, t_mono) in sorted(phases.items()):
        parts.append(f"{label}:{time.monotonic() - t_mono:.1f}s")
    if idle_sec is None:
        window = f"窗口=forward内 in_flight={waited:.1f}s"
    else:
        own = f" 进程静默={process_sec:.1f}s" if process_sec is not None else ""
        window = f"窗口=整机日志静默 日志静默={waited:.1f}s{own}"
    return (
        f"[verl-omni] STALL-DUMP rank={rank} {window} "
        f"in_flight_phases={','.join(parts) or '(none)'} "
        f"time={_phase_wall_stamp(time.time())} — 下面是全部线程的 Python 栈"
    )


def _stall_marker_path(log_path):
    """标记文件路径：``<共享日志>.stalled``。没给日志路径就返回 ``""``（不猜）。"""
    return (log_path + _STALL_MARKER_SUFFIX) if log_path else ""


def _write_stall_marker(log_path, banner):
    """整机静默判据触发时落一个标记文件，让启动脚本不必从 mtime 二次推断。

    理由见 ``_STALL_MARKER_SUFFIX`` 的注释：快照自己会刷新共享日志的 mtime，
    于是「日志静默 N 秒就判死」这条判据会被自己的诊断输出顶掉。这里把包内
    量过的结论直接写出来，启动脚本只认「本轮起跑之后有没有出现过这个文件」。

    写不进去**只打一行**、绝不抛：诊断通道不许把训练搞挂；但也绝不静默——
    「装了却没人看见」是本仓栽过最多的坑。返回是否写成。
    """
    path = _stall_marker_path(log_path)
    if not path:
        return False
    try:
        with open(path, "a", encoding="utf-8") as fh:
            fh.write(
                f"{_phase_wall_stamp(time.time())} rank={_dist_rank()} {banner}\n"
            )
            fh.flush()
        return True
    except Exception as exc:
        print(
            f"[verl-omni] STALL 标记写不进去（{path}）：{type(exc).__name__}: {exc}"
            " —— 启动脚本只能退回看日志 mtime，那一路上限必须小于本快照的间隔",
            flush=True,
        )
        return False


def _faulthandler_sink():
    """faulthandler 需要一个**有 fd** 的文件对象（它直接 write(2)）。

    pytest 的 ``capsys`` 那种内存流没有可用的 fileno，于是退回真实 stderr
    （fd 2 —— ray 正是从这里收 worker 日志）。两个都没有就返回 None，
    调用方打印一行说明，**不静默跳过**。
    """
    import sys

    for cand in (getattr(sys, "stderr", None), getattr(sys, "__stderr__", None)):
        if cand is None or not hasattr(cand, "fileno"):
            continue
        try:
            cand.fileno()
            return cand
        except Exception:
            continue
    return None


def _stall_watchdog_loop():
    import faulthandler

    while not _STALL_WATCHDOG_STOP[0]:
        time.sleep(max(_STALL_DUMP_POLL_SEC, 0.01))
        try:
            now = time.monotonic()
            # 两路取其一：forward 在飞（老判据）优先级更高，它的 banner 能指出卡在哪个相位。
            if _stall_dump_due(
                _FWD_INFLIGHT_SINCE[0], now, _STALL_DUMP_SEC, _STALL_DUMP_COUNT[0], _STALL_DUMP_MAX
            ):
                _STALL_DUMP_COUNT[0] += 1
                waited = now - _FWD_INFLIGHT_SINCE[0]
                print(_stall_dump_line(_dist_rank(), waited, dict(_MM_PHASE_ENTER)), flush=True)
            else:
                idle_sec, mtime = _log_idle(_STALL_DUMP_LOG, time.time())
                if not _stall_idle_due(
                    idle_sec, mtime, _STALL_DUMP_IDLE_SEC, _STALL_DUMP_COUNT[0],
                    _IDLE_DUMP_MTIME[0], _STALL_DUMP_MAX,
                ):
                    continue
                _STALL_DUMP_COUNT[0] += 1
                _IDLE_DUMP_MTIME[0] = mtime   # 这一段静默已打快照，等日志再次前进
                own = time.monotonic() - _LAST_PROGRESS[0] if _LAST_PROGRESS[0] > 0.0 else None
                banner = _stall_dump_line(
                    _dist_rank(), idle_sec, dict(_MM_PHASE_ENTER), idle_sec=idle_sec, process_sec=own
                )
                print(banner, flush=True)
                # 顺手落标记文件：启动脚本的判死线不再依赖会被本快照污染的日志 mtime。
                # 放在 print 之后 —— 即使写标记失败，栈也已经在日志里了。
                _write_stall_marker(_STALL_DUMP_LOG, banner)
                # 未清相位：这份快照就是要看在手的那几段。
            sink = _faulthandler_sink()
            if sink is None:
                print("[verl-omni] STALL-DUMP 拿不到可写 fd 的 stderr，栈打不出来", flush=True)
            else:
                faulthandler.dump_traceback(file=sink, all_threads=True)
        except Exception as exc:  # 诊断线程绝不许把训练搞挂
            print(f"[verl-omni] STALL-DUMP failed: {type(exc).__name__}: {exc}", flush=True)


def patch_stall_dump_watchdog(module):
    """装一个守护线程：卡住就把全部线程的 Python 栈 dump 出来。

    两个窗口，任一触发都 dump：

    * ``窗口=forward内`` —— 进了 forward 没出来（原来唯一的判据），阈值
      ``Q36_STALL_DUMP_SEC``（``MINICPMO_MM_TIMING=1`` 时默认 180s）；
    * ``窗口=整机日志静默`` —— 共享日志 ``Q36_STALL_DUMP_LOG`` 的 mtime 超过
      ``Q36_STALL_DUMP_IDLE_SEC`` 秒没前进（诊断轮默认 300s）。加这一路的直接
      原因见 ``_STALL_DUMP_LOG`` 的注释：run#10 的卡死整个发生在 forward 之后，
      老判据看不见它；而**按本进程计时**会误报（actor 生成等待期可以 19 分钟
      不打一行）。

    这一路触发时会顺手落一个标记文件 ``<共享日志>.stalled``（``_write_stall_marker``）：
    快照自己会刷新共享日志的 mtime，启动脚本若只看 mtime，那条判死线会被**自己的
    诊断输出**顶掉、结构上永不触发（run#11 实测）。标记文件把包内量过的结论直接
    交给启动脚本，不再二次推断。

    安装时**哪一路开了、哪一路没开都打出来**；两个窗口都关则不装线程。
    幂等；轮与轮之间靠 ``_STALL_DUMP_COUNT`` 限次。
    """
    import threading

    if _STALL_DUMP_SEC <= 0.0 and _STALL_DUMP_IDLE_SEC <= 0.0:
        return
    if getattr(module, _STALL_DUMP_FLAG, False):
        return
    setattr(module, _STALL_DUMP_FLAG, True)
    _STALL_WATCHDOG_STOP[0] = False
    thread = threading.Thread(
        target=_stall_watchdog_loop, name="verl-omni-stall-dump", daemon=True
    )
    thread.start()
    # 「哪一路开着」必须写清楚：本仓反复栽在「以为诊断开着、其实没装」上，
    # 而「整机静默」这一路依赖外部给的日志路径，最容易在换启动脚本时悄悄失效。
    fwd_window = (
        f"forward 超过 {_STALL_DUMP_SEC:.0f}s 没出来"
        if _STALL_DUMP_SEC > 0.0
        else "forward 内那一路：关（Q36_STALL_DUMP_SEC=0）"
    )
    if _STALL_DUMP_IDLE_SEC > 0.0 and _STALL_DUMP_LOG:
        idle_window = (
            f"整机日志静默超过 {_STALL_DUMP_IDLE_SEC:.0f}s（看 {_STALL_DUMP_LOG} 的 mtime）"
            f"，触发时另落标记 {_stall_marker_path(_STALL_DUMP_LOG)} 供启动脚本判死"
        )
    elif _STALL_DUMP_LOG:
        idle_window = "整机静默那一路：关（Q36_STALL_DUMP_IDLE_SEC=0）"
    else:
        idle_window = (
            "整机静默那一路：**关**（没给 Q36_STALL_DUMP_LOG，读不到日志 mtime 就不猜）"
            " —— 卡在 forward 之后的那类死锁本轮不会有栈"
        )
    print(
        f"[verl-omni] Qwen3.6-whisper stall-dump watchdog started "
        f"(最多 {_STALL_DUMP_MAX} 次；{fwd_window}；{idle_window})",
        flush=True,
    )


def patch_mm_phase_trace(module):
    """把 `enter/exit` 相位行挂到 visual / audio / audio_proj / llm 四个模块上。

    只在 ``MINICPMO_MM_TIMING=1`` 时安装（默认关，生产一行都不多打）。
    幂等；解析不到的段**打印出来**而不是静默跳过 —— 上一轮「以为有诊断、
    其实没装」正是这类日志最难查的地方。

    **必须在 ``patch_visual_fsdp_unshard`` / ``patch_audio_encoder_fsdp_unshard``
    之前注册**：torch 的 pre-hook 按注册顺序跑，而那两个 hook 一进门就发
    all-gather（``unshard()``）。挂晚了，enter 行会排在集合通信**之后** ——
    「卡在塔的 unshard 里」这一形态就只剩塔自己的 `n=28/28` 一行，看不出是谁在等谁。
    """

    if not _MM_TIMING:
        return
    if getattr(module, _MM_PHASE_FLAG, False):
        return

    installed, missing = [], []
    for label, candidates in _MM_PHASE_ATTRS:
        path, sub = _resolve_submodule(module, candidates)
        if sub is None:
            missing.append(label)
            continue
        counter = _MM_PHASE_COUNTERS.setdefault(label, [0])
        pre, post = _mm_phase_hook_factory(label, counter)
        sub.register_forward_pre_hook(pre, with_kwargs=True)
        sub.register_forward_hook(post, with_kwargs=True)
        installed.append(f"{label}@{'.'.join(path)}")

    setattr(module, _MM_PHASE_FLAG, True)
    print(
        "[verl-omni] Qwen3.6-whisper mm phase trace installed: "
        f"{', '.join(installed) or '(none)'}"
        + (f" — ⚠ 未解析到: {', '.join(missing)}" if missing else ""),
        flush=True,
    )


def _tower_is_frozen(unit):
    """FSDP 子单元里是否没有任何可训练参数。判定失败时按「不冻结」处理
    （退回旧行为，宁可留着死锁风险也不去动 FSDP2 的状态机）。"""
    try:
        return not any(p.requires_grad for p in unit.parameters())
    except Exception:
        return False


def _collect_tower_fsdp_units(module):
    """列出 vision / audio 塔内被 FSDP2 单独 wrap 的子单元。

    返回 ``[(label, [(dotted_name, unit), ...]), ...]``，两级都按名字排序。
    **每次 forward 现算**：FSDP wrap 发生在 ``configure_model`` 之后，
    安装期枚举必然是空的（日志里那句 `FSDP children: []` 就是这个原因）。
    """
    towers = []
    for label, candidates in (
        ("visual", _VISUAL_ATTR_CANDIDATES),
        ("audio", _AUDIO_ATTR_CANDIDATES),
    ):
        _, sub = _resolve_submodule(module, candidates)
        if sub is None:
            continue
        units = sorted(
            [
                (name, child)
                for name, child in sub.named_modules()
                if callable(getattr(child, "unshard", None))
            ],
            key=lambda name_child: name_child[0],
        )
        towers.append((label, units))
    return towers


def _rank_uniform_tower_unshard_pre_hook(counter_holder):
    """顶层 forward pre-hook：对每个模态塔的 FSDP 子单元做 reshard → unshard。

    打印故意做成**每个 rank、每次 forward 一行**（前 ``_MM_TRACE_FIRST_N`` 次，
    出错则永远打）。跨 rank 比这几个字段就能一眼判死锁，不必再等 18 分钟：
    ``call=`` 必须一样，``n=`` 必须一样，``has_image`` / ``has_audio`` 允许不一样
    （它们只说明「这批有没有图」，不再影响集合通信次数）。

    ``MINICPMO_MM_TIMING=1`` 时另外压栈进入时刻与这批模态规模，由 post-hook
    打一行 ``fwd-timing``：那是「图像 rank 到底是在算、还是在等」的判据。
    """
    def _hook(mod, args, kwargs):
        counter_holder[0] += 1
        call_no = counter_holder[0]
        t_enter = time.monotonic() if _MM_TIMING else 0.0
        t_enter_wall = time.time() if _MM_TIMING else 0.0

        data = kwargs.get("data") or (args[0] if args else None)
        target = data if isinstance(data, dict) else kwargs
        _note_progress()   # 心跳：一次 forward 起步了（backward 卡死靠这一路才有参照点）
        has_image = _modality_present(target.get("pixel_values"))
        has_audio = _modality_present(target.get("audio_features"))
        n_pixels = _mm_size(target.get("pixel_values")) if _MM_TIMING else 0
        n_audio = _mm_size(target.get("audio_features")) if _MM_TIMING else 0

        if _MM_TIMING and call_no <= _MM_TIMING_FIRST_N:
            # 入场行**必须打在所有集合通信之前**：下面紧跟着的 unshard 本身就是
            # all-gather，卡在那里同样要留证据，等它就没意义了。print+flush 是
            # 纯本地动作，不产生任何集合通信，所以各 rank 的通信次数/顺序不变。
            print(
                _fwd_enter_line(_dist_rank(), call_no, has_image, has_audio, n_pixels, n_audio, t_enter_wall),
                flush=True,
            )

        towers = _collect_tower_fsdp_units(mod)
        unsharded, failed, per_tower = 0, [], []
        for label, units in towers:
            ok_here = 0
            for name, unit in units:
                try:
                    if _tower_is_frozen(unit):
                        if os.environ.get("MINICPMO_ISOLATE_MEDIA_ENCODERS", "1") == "1":
                            keep_unsharded = getattr(unit, "set_reshard_after_forward", None)
                            if callable(keep_unsharded):
                                keep_unsharded(False, recurse=False)
                        reshard = getattr(unit, "reshard", None)
                        if callable(reshard):
                            # 先归位：把「上一轮用过/没用过」的残留状态拉平，
                            # 让下面的 unshard() 一定是真 all-gather。
                            reshard()
                    unit.unshard()
                    ok_here += 1
                except Exception as exc:
                    failed.append(f"{label}:{name}: {type(exc).__name__}: {exc}")
            per_tower.append(f"{label}:{ok_here}/{len(units)}")
            unsharded += ok_here

        # 卡死 dump 的计时起点：进了 forward 就算在飞行中，出 forward 才清零。
        # 无条件写（两次 float 赋值，不改变任何行为）：这样
        # ``Q36_STALL_DUMP_SEC`` 单独打开、没开 MINICPMO_MM_TIMING 时也有效。
        _FWD_INFLIGHT_SINCE[0] = time.monotonic()

        if _MM_TIMING:
            # 栈里只放「进入时刻 + 这批的规模」，出栈在 post-hook；
            # 记 unshard 结束时刻是为了把「gather 塔参数」与「真算」分开
            # —— 前者慢是通信问题，后者慢才是算子/精度问题。
            _FWD_TIMING_STACK.append(
                (call_no, has_image, has_audio, n_pixels, n_audio, t_enter, time.monotonic())
            )

        if failed or call_no <= _MM_TRACE_FIRST_N or _MM_TRACE:
            print(
                f"[verl-omni] tower-unshard rank={_dist_rank()} call={call_no} "
                f"has_image={int(has_image)} has_audio={int(has_audio)} "
                f"towers={','.join(per_tower) or '(none)'} n={unsharded} "
                f"failed={failed or '(none)'}",
                flush=True,
            )

    return _hook


def _rank_uniform_tower_reshard_post_hook():
    """顶层 forward post-hook：统一把冻结塔 reshard 回去。

    只做本地释放，不发集合通信；目的是让每个 rank 离开 forward 时的 FSDP
    状态一致（下一轮 pre-hook 的 `unshard()` 才会在每个 rank 上都真发），
    并且把「这批没用到塔」的 rank 的内存及时还掉。
    """
    def _hook(mod, args, output):
        # 出了 forward 就不再算「在飞行中」——卡死 dump 只对卡住的那一轮有话说。
        # 但**心跳照记**：forward 之后还有 backward/优化器，那一段同样会卡死。
        _FWD_INFLIGHT_SINCE[0] = 0.0
        _note_progress()

        if _MM_TIMING and _FWD_TIMING_STACK:
            (
                call_no,
                has_image,
                has_audio,
                n_pixels,
                n_audio,
                t_enter,
                t_unshard,
            ) = _FWD_TIMING_STACK.pop()
            total_s = time.monotonic() - t_enter
            unshard_s = t_unshard - t_enter
            if _FWD_TIMING_STACK:
                # 某次 forward 抛过异常 → 它的 pre-hook 没等到 post-hook，栈底留了
                # 陈货（LIFO 保证当前这次仍取到自己的数）。报出来，别让栈无限长。
                print(
                    f"[verl-omni] fwd-timing-leftover rank={_dist_rank()} depth={len(_FWD_TIMING_STACK)} "
                    f"popped={call_no} current={_UNIFORM_UNSHARD_COUNTER[0]}"
                    f"（上一次 forward 抛过异常？）",
                    flush=True,
                )
            if call_no <= _MM_TIMING_FIRST_N or total_s >= _MM_TIMING_SLOW_SEC:
                print(
                    _fwd_timing_line(
                        _dist_rank(), call_no, has_image, has_audio, n_pixels, n_audio, unshard_s, total_s
                    ),
                    flush=True,
                )

        failed = []
        for label, units in _collect_tower_fsdp_units(mod):
            for name, unit in units:
                if not _tower_is_frozen(unit):
                    continue  # 可训练参数的状态机交给 FSDP2 自己管
                reshard = getattr(unit, "reshard", None)
                if not callable(reshard):
                    continue
                try:
                    reshard()
                except Exception as exc:
                    failed.append(f"{label}:{name}: {type(exc).__name__}: {exc}")
        if failed:
            print(
                f"[verl-omni] tower-reshard rank={_dist_rank()} "
                f"failed={failed}",
                flush=True,
            )
        return None

    return _hook


def patch_rank_uniform_tower_unshard(module):
    """在**顶层 module** 上挂模态塔的 reshard→unshard（pre）与 reshard（post）。

    幂等（``_UNIFORM_UNSHARD_FLAG``）。必须在 `_normalize_pixel_values_hook`
    之前注册：那个 hook 会在 compute_log_prob 路径上删掉 ``pixel_values``，
    它先跑的话这行的 ``has_image`` 就永远是 0，诊断价值全没了。
    """
    if getattr(module, _UNIFORM_UNSHARD_FLAG, False):
        return

    module.register_forward_pre_hook(
        _rank_uniform_tower_unshard_pre_hook(_UNIFORM_UNSHARD_COUNTER),
        with_kwargs=True,
    )
    module.register_forward_hook(_rank_uniform_tower_reshard_post_hook())
    setattr(module, _UNIFORM_UNSHARD_FLAG, True)

    # 此刻通常还没 wrap，枚举为空是正常的 —— 打印出来免得下次有人以为它坏了。
    _now = _collect_tower_fsdp_units(module)
    print(
        "[verl-omni] Qwen3.6-whisper rank-uniform tower unshard hooks installed on "
        f"{type(module).__name__} (此刻枚举到: "
        f"{', '.join(f'{l}:{len(u)}' for l, u in _now) or '(none)'} — "
        "FSDP wrap 在 configure_model 之后，每次 forward 会重新枚举). "
        "每个 rank 每轮对同一批子单元做 reshard→unshard，all-gather 次数与是否带图无关。",
        flush=True,
    )


def patch_visual_fsdp_unshard(module):
    """Install FSDP unshard hook on the visual encoder (``model.visual``).

    新模型视觉塔嵌套在 ``module.model.visual``，与旧模型 ``module.vpm`` 不同。
    与旧 ``patch_audio_encoder_fsdp_unshard`` 同症同方，仅目标改名。
    """
    if getattr(module, _VISUAL_UNSHARD_FLAG, False):
        return

    path, visual_sub = _resolve_submodule(module, _VISUAL_ATTR_CANDIDATES)
    if visual_sub is None:
        print(
            "[verl-omni] Qwen3.6-whisper visual encoder not found under "
            f"{[p for p in _VISUAL_ATTR_CANDIDATES]}; skipping FSDP unshard patch. "
            "If training fails with 'mixed torch.Tensor and DTensor' in the visual encoder, "
            "this is why.",
            flush=True,
        )
        return

    hook = _unshard_pre_hook_factory("visual", _VISUAL_UNSHARD_COUNTER)
    visual_sub.register_forward_pre_hook(hook)
    setattr(module, _VISUAL_UNSHARD_FLAG, True)

    fsdp_children = [
        n for n, m in visual_sub.named_modules()
        if callable(getattr(m, "unshard", None))
    ][:20]
    print(
        f"[verl-omni] Qwen3.6-whisper visual encoder FSDP unshard hook installed on "
        f"{'.'.join(path)} -> {type(visual_sub).__name__} (FSDP children: {fsdp_children}).",
        flush=True,
    )


def patch_audio_encoder_fsdp_unshard(module):
    """Install FSDP unshard hook on the audio encoder (``model.audio_encoder``).

    新模型音频塔嵌套在 ``module.model.audio_encoder``，与旧模型 ``module.apm`` 不同。
    """
    if getattr(module, _AUDIO_UNSHARD_FLAG, False):
        return

    path, audio_sub = _resolve_submodule(module, _AUDIO_ATTR_CANDIDATES)
    if audio_sub is None:
        print(
            "[verl-omni] Qwen3.6-whisper audio encoder not found under "
            f"{[p for p in _AUDIO_ATTR_CANDIDATES]}; skipping FSDP unshard patch. "
            "If training fails with 'mixed torch.Tensor and DTensor' in the audio encoder, "
            "this is why.",
            flush=True,
        )
        return

    hook = _unshard_pre_hook_factory("audio", _AUDIO_UNSHARD_COUNTER)
    audio_sub.register_forward_pre_hook(hook)
    setattr(module, _AUDIO_UNSHARD_FLAG, True)

    fsdp_children = [
        n for n, m in audio_sub.named_modules()
        if callable(getattr(m, "unshard", None))
    ][:20]
    print(
        f"[verl-omni] Qwen3.6-whisper audio encoder FSDP unshard hook installed on "
        f"{'.'.join(path)} -> {type(audio_sub).__name__} (FSDP children: {fsdp_children}).",
        flush=True,
    )


def build_qwen36_forward_adapter(module):
    """Install NPU-required patches on the Qwen3.6-whisper module. Returns the module.

    新模型 forward 签名已与 verl 兼容，无需重写 forward。仅安装：
      1. visual encoder FSDP unshard hook
      2. audio encoder FSDP unshard hook
      3. 预计算 embedding 注入（仅 MINICPMO_USE_PRECOMPUTE=1 且 cache 目录存在时）

    Idempotent via ``_FORWARD_FLAG``.
    """
    if getattr(module, _FORWARD_FLAG, False):
        return module

    # 0. 相位轨迹（MINICPMO_MM_TIMING=1 才装）。**注册顺序即执行顺序**：
    #    它必须排在下面的 FSDP unshard hook 之前，否则「塔的 enter 行」会排在
    #    塔自己的 all-gather 之后 —— 卡在 unshard 里的时候就没有证据了。
    #    见 `patch_mm_phase_trace` 的 docstring。
    patch_mm_phase_trace(module)

    # 0a. 卡死栈 dump 线程（Q36_STALL_DUMP_SEC，诊断轮默认 180s）。
    #     worker 在别的节点上、py-spy 又没权限，唯一能拿到栈的办法是进程自己打。
    patch_stall_dump_watchdog(module)

    # 0b. rank-uniform 模态塔 unshard —— 必须在 1/2 与下面的
    #    _normalize_pixel_values_hook 之前注册（后者会删 pixel_values，
    #    先跑就看不到 has_image 了）。见 `patch_rank_uniform_tower_unshard`。
    patch_rank_uniform_tower_unshard(module)

    # 1. FSDP unshard hooks — always install, even with precompute cache
    # (compute_log_prob / ref_log_prob paths re-forward without precomputed embeds;
    #  cache miss in those paths needs the unshard hook to avoid DTensor mismatch).
    # See memory: feedback_fsdp2_npu_model_cpu_nondeterministic.md
    # 注：这两个 hook 现在**只承担诊断**（「这个 rank 到底进没进塔」）。
    # 上面的顶层 hook 已经把同样的子单元 unshard 过了，这里的 unshard() 是
    # no-op（FSDP2 的 `if self.is_unsharded: return`），不发集合通信 ——
    # 千万不要把 rank-invariance 的责任再挪回这里。
    patch_visual_fsdp_unshard(module)
    patch_audio_encoder_fsdp_unshard(module)

    # 1c. Patch verl_F.entropy_from_logits to always use chunking
    # verl's prepare_model_outputs calls entropy_from_logits even when
    # entropy_coeff=0 (because _compute_old_log_prob hardcodes calculate_entropy=True).
    # The engine_config.entropy_from_logits_with_chunking flag is not reliably
    # propagated from hydra overrides (hydra rebuilds fsdp_config object).
    # Fix: directly patch verl_F.entropy_from_logits to use chunked version.
    try:
        from verl.utils import torch_functional as verl_F
        if not getattr(verl_F.entropy_from_logits, "_q36_chunked", False):
            _chunk_size = int(os.environ.get("Q36_ENTROPY_CHUNK_SIZE", "512"))
            def _chunked_entropy_from_logits(logits):
                # verl's entropy_from_logits_with_chunking assumes 2D (batch, vocab)
                # but use_remove_padding=False gives 3D (batch, seq_len, vocab).
                # Flatten to 2D, compute chunked, reshape back.
                orig_shape = logits.shape
                if logits.dim() == 3:
                    logits = logits.view(-1, orig_shape[-1])  # (batch*seq, vocab)
                entropy = torch.zeros(logits.shape[0], device=logits.device)
                for i in range(0, logits.shape[0], _chunk_size):
                    logits_chunk = logits[i : i + _chunk_size].float()
                    pd_chunk = torch.nn.functional.softmax(logits_chunk, dim=-1)
                    entropy_chunk = torch.logsumexp(logits_chunk, dim=-1) - torch.sum(pd_chunk * logits_chunk, dim=-1)
                    entropy[i : i + _chunk_size] = entropy_chunk
                if len(orig_shape) == 3:
                    entropy = entropy.view(orig_shape[0], orig_shape[1])
                return entropy
            _chunked_entropy_from_logits._q36_chunked = True
            verl_F.entropy_from_logits = _chunked_entropy_from_logits
            print(f"[verl-omni] Qwen3.6-whisper: patched entropy_from_logits to use chunking (chunk_size={_chunk_size}, 3D-aware)", flush=True)
    except Exception as e:
        print(f"[verl-omni] Qwen3.6-whisper: failed to patch entropy_from_logits: {e}", flush=True)

    # 1b. Forward pre-hook: normalize pixel_values from list to tensor
    # verl's batch collation may wrap pixel_values back into a list after
    # mm_inputs.py flattened it. modeling_qwen3_5_moe.py's get_image_features
    # does pixel_values.type() which fails on list.
    def _normalize_pixel_values_hook(mod, args, kwargs):
        # verl 的 forward_step 调用 self.module(**model_inputs, use_cache=False)
        # pixel_values / tgt_sizes 直接作为 kwargs 传入，不是包在 data dict 里。
        # 两种调用方式都要支持：
        #   1. module(data=data_dict)  — rollout 路径
        #   2. module(pixel_values=..., tgt_sizes=..., input_ids=...)  — compute_log_prob 路径
        data = kwargs.get("data") or (args[0] if args else None)
        target = data if isinstance(data, dict) else kwargs

        pv = target.get("pixel_values")
        if isinstance(pv, list):
            print(f"[verl-omni] _normalize_pixel_values_hook: pixel_values is list, flattening...", flush=True)
            flattened = []
            def _collect(x):
                if isinstance(x, torch.Tensor):
                    flattened.append(x)
                elif isinstance(x, (list, tuple)):
                    for sub in x:
                        _collect(sub)
            _collect(pv)
            if flattened:
                if len(flattened) == 1:
                    target["pixel_values"] = flattened[0]
                else:
                    try:
                        target["pixel_values"] = torch.cat(flattened, dim=0)
                    except Exception:
                        target["pixel_values"] = torch.stack(flattened, dim=0)
                print(f"[verl-omni] _normalize_pixel_values_hook: flattened to {target['pixel_values'].shape}", flush=True)

        ts = target.get("tgt_sizes")
        if isinstance(ts, list):
            flattened_ts = []
            def _collect_ts(x):
                if isinstance(x, torch.Tensor):
                    flattened_ts.append(x)
                elif isinstance(x, (list, tuple)):
                    for sub in x:
                        _collect_ts(sub)
            _collect_ts(ts)
            if flattened_ts:
                if len(flattened_ts) == 1:
                    target["tgt_sizes"] = flattened_ts[0]
                else:
                    try:
                        target["tgt_sizes"] = torch.cat(flattened_ts, dim=0)
                    except Exception:
                        target["tgt_sizes"] = torch.stack(flattened_ts, dim=0)

        # Qwen3-VL 用 image_grid_thw 而不是 tgt_sizes
        gthw = target.get("image_grid_thw")
        if isinstance(gthw, list):
            flattened_gthw = []
            def _collect_gthw(x):
                if isinstance(x, torch.Tensor):
                    flattened_gthw.append(x)
                elif isinstance(x, (list, tuple)):
                    for sub in x:
                        _collect_gthw(sub)
            _collect_gthw(gthw)
            if flattened_gthw:
                if len(flattened_gthw) == 1:
                    target["image_grid_thw"] = flattened_gthw[0]
                else:
                    try:
                        target["image_grid_thw"] = torch.cat(flattened_gthw, dim=0)
                    except Exception:
                        target["image_grid_thw"] = torch.stack(flattened_gthw, dim=0)

        # compute_log_prob 路径：input_ids 没有被 processor 展开（没有 image token），
        # 但 pixel_values 仍然存在。modeling_qwen3_5_moe.py 的 get_placeholder_mask
        # 会检查 input_ids 里有没有 image token——如果没有但 pixel_values 存在，
        # 会报 "Image features and image tokens do not match"。
        # 修复：如果 input_ids 里没有 image token，清除 pixel_values 和 image_grid_thw。
        input_ids = target.get("input_ids")
        if isinstance(input_ids, torch.Tensor) and pv is not None:
            image_token_id = 248056  # <|image_pad|>
            has_image_token = (input_ids == image_token_id).any().item()
            if not has_image_token:
                # input_ids 里没有 image token — 这是 compute_log_prob 路径
                # 清除 pixel_values 和 image_grid_thw，跳过 image features 计算
                if "pixel_values" in target:
                    del target["pixel_values"]
                if "image_grid_thw" in target:
                    del target["image_grid_thw"]
                if "pixel_values" in kwargs:
                    del kwargs["pixel_values"]
                if "image_grid_thw" in kwargs:
                    del kwargs["image_grid_thw"]
                print(f"[verl-omni] _normalize_pixel_values_hook: no image token in input_ids, cleared pixel_values+grid_thw (compute_log_prob path)", flush=True)
    module.register_forward_pre_hook(_normalize_pixel_values_hook, with_kwargs=True)

    # 2. Precomputed embedding injection —— **显式 opt-in，默认关**。
    #
    # 2026-10-14：原来只判 ``MINICPMO_EMBED_CACHE_DIR`` 非空就启用。而入口脚本
    # （run_qwen36_whisper_gspo_npu_omni_mix_genrm.sh:52）把它默认指向一个
    # **不存在的目录**（embed_cache_qwen36_sampleall_empty），于是「根本没打算用
    # precompute」被实现成了「缓存 100% miss + 塔被多冻一遍 + 一行容易被忽略的告警」。
    # 而且 qwen3.6 这条链上 precompute 的注入端**没有任何调用点**
    # （``_inject_precomputed_embeddings`` 只被 minicpmo_5_0 的 data-dict forward
    # 调用），所以那一次冻结买到的是零收益。
    #
    # 现在拆成两个变量，语义分开：
    #   WHERE   ``MINICPMO_EMBED_CACHE_DIR``   —— 缓存在哪（可以一直留着，不表示要开）
    #   WHETHER ``MINICPMO_USE_PRECOMPUTE``    —— 要不要走（**默认 0 = 不走**）
    # 两个都给全、且目录**确实存在**，才真的启用；否则宁可 raise 也不静默降级
    # ——「cache miss 必须 FATAL」这条铁律在 precompute.py 的 docstring 里写了两处，
    # 却一处实现都没有（读取侧静默 None、注入侧静默填零），这里补上入口那一道。
    _precompute_cache_dir = os.environ.get("MINICPMO_EMBED_CACHE_DIR", "")
    _precompute_on = os.environ.get("MINICPMO_USE_PRECOMPUTE", "0") == "1"
    if _precompute_on:
        if not _precompute_cache_dir:
            raise RuntimeError(
                "MINICPMO_USE_PRECOMPUTE=1 但没有给 MINICPMO_EMBED_CACHE_DIR —— "
                "不知道去哪个目录读缓存。要么把 cache 目录补上，要么把 "
                "MINICPMO_USE_PRECOMPUTE 置 0（默认）走实时前向。"
            )
        if not os.path.isdir(_precompute_cache_dir):
            raise RuntimeError(
                f"MINICPMO_USE_PRECOMPUTE=1 但缓存目录不存在：{_precompute_cache_dir!r}。"
                " 这种配置下每一行都会 cache miss，而 miss 的兜底是**静默全零 embedding**"
                "（precompute.py 的 docstring 把它写成铁律要 raise，代码里没有），"
                "训练会照跑、loss 照降、数值全错。要么先生成缓存，要么把 "
                "MINICPMO_USE_PRECOMPUTE 置 0（默认）。"
            )
        from .precompute import patch_precomputed_embeddings

        patch_precomputed_embeddings(module, _precompute_cache_dir)

    setattr(module, _FORWARD_FLAG, True)
    print(
        "[verl-omni] Qwen3.6-whisper forward adapter installed: "
        "rank-uniform tower unshard hooks (顶层，每 rank 每轮一致) + visual/audio 诊断 hook; "
        f"precompute={'ON ' + _precompute_cache_dir if _precompute_on else 'off'}"
        f"（MINICPMO_USE_PRECOMPUTE={'1' if _precompute_on else '0'}，默认 0）; "
        "forward 签名已兼容 verl keyword-only 调用，无需重写 forward。",
        flush=True,
    )
    return module
