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
"""Build Qwen3.6-whisper's ``multi_modal_inputs`` without re-decoding the prompt.

The defect this replaces
------------------------
``AgentLoopWorker._compute_multi_modal_inputs`` rebuilds the processor inputs for
training like this::

    current_text = self.tokenizer.decode(input_ids.squeeze(0), skip_special_tokens=True)
    multi_modal_inputs = build_multimodal_processor_inputs(self.processor, text=[current_text], ...)

For a Qwen-style processor that round-trips.  For MiniCPM-o / Qwen3.6-whisper it
silently destroys exactly the thing training needs.

``skip_special_tokens=True`` strips every sentinel the model's
``MiniCPMOProcessor._convert`` scans for. The re-processed text contains no
media markers at all, so ``image_bound`` / ``audio_bounds`` come back **empty**.
The tensors still have the right dtype and a plausible shape, nothing raises,
and ``get_vllm_embedding`` then scatters zero vision embeddings into the
sequence -- a wrong-answer machine that reports no error.

The fix
-------
Do not re-derive the text. The expanded ``input_ids`` are already the ground
truth, so scan them directly for the sentinels and emit bounds in the padded
training coordinate system by construction. Pixels and audio features are
obtained from the two processor entry points that are **text-independent** --
``process_image`` and ``audio_feature_extract`` -- so nothing depends on a
decode round-trip.

与新模型的差异（vs MiniCPM-o 5.0）
---------------------------------
MiniCPM-o 5.0 用文本哨兵 token（``im_start_id`` / ``im_end_id`` /
``slice_start_id`` / ``slice_end_id`` / ``audio_start_id`` / ``audio_end_id``）。

Qwen3.6-35B-A3B-whisper-0814-rl 改用 config.json 顶层显式 token id：
  - ``image_token_id = 248056``
  - ``video_token_id = 248057``
  - ``audio_token_id = 248076``
  - ``vision_start_token_id = 248053``
  - ``vision_end_token_id   = 248054``

显式 token id 让 bounds 扫描更直接：``image_bound`` 由连续 ``image_token_id``
区间的 ``[start, end]`` 对组成，``audio_bounds`` 同理对 ``audio_token_id``。
``video_bound`` 由连续 ``video_token_id`` 区间组成（新模态，需新增）。

**关键不变量**（See memory: feedback_precompute_cache_miss_fatal.md）：
  ``audio_bounds[i]`` 必须是 ``[[s, e]]``（pair 列表），**不是** ``[s, e]``
  （单 pair）——否则 ``get_omni_embedding`` 的 ``for embs, bound in
  zip(audio_embs, bounds)`` 会把 ``bound[0]`` 当 int 解包失败。

Scope
-----
Installed from ``Qwen36WhisperThinkerAdapter.configure_processor`` and gated on
the processor being MiniCPM-o's (same processor class as 5.0), so other models
in the same process keep upstream behaviour.
"""

import logging
import os
import torch

logger = logging.getLogger(__name__)

_PATCH_FLAG = "_verl_minicpmo_mm_inputs_patch"  # 复用同一 flag，避免与 5.0 双开时冲突
_DISABLE_ENV = "MINICPMO_DISABLE_MM_INPUTS_PATCH"
_METHOD_NAME = "_compute_multi_modal_inputs"
_LOG_PREFIX = "[verl-omni] Qwen3.6-whisper multi_modal_inputs"

_first_call_reported = False
_mismatch_reported = False
_compact_span_recovered = 0
_compact_span_reported = False
# 训练侧（postprocess 里 ``input_ids = cat(prompts, responses)`` 之后）那一次调用。
# 用 list 当栈：同进程里每条样本的 postprocess 都会进来一次，退出必须还原，
# 否则下一条样本在 rollout 侧（_compute_score）的调用会被误判成训练侧而重新抛。
_TRAIN_PHASE = []

__all__ = [
    "apply_minicpmo_mm_inputs_patch",
    "apply_train_prompt_expand_patch",
    "build_minicpmo_multi_modal_inputs",
]


# 模态 token ID 现在统一由 ``geometry.py`` 持有（那里是唯一的判定处，并附了
# 来源：ckpt config.json + tokenizer.json 复核）。这里保留命名引用以便阅读，
# 实际扫描用 geometry 的常量。
#
# 训练序列里出现的形态（两侧必须逐 token 一致）：
#
# image : <|vision_start|> 248053 + <|image_pad|> 248056 * N + <|vision_end|> 248054
# video : <|vision_start|> 248053 + <|video_pad|> 248057 * N + <|vision_end|> 248054
# audio : <|audio_start|>  248070 + <unk>          * N    + <|audio_end|> 248071
#
# 其中 image 的 N 由训练侧 prompt 展开补上（apply_train_prompt_expand_patch），
# audio 的展开由 dataset 侧 HF processor 完成（`(<audio>./</audio>)`）。
# 注意 248078 是 ``<image>`` 而不是 ``<|vision_start|>`` —— 修复前的扫描器把
# 两者搞混，一个 span 都扫不到。
from .geometry import (  # noqa: E402  (紧贴注释，便于对照)
    diag_enabled as _diag_enabled,
    grounding_line as _grounding_line,
    repeat_line as _repeat_line,
)


def _is_minicpmo_processor(processor) -> bool:
    """True when this processor is MiniCPM-o's, shim subclass included.

    ``processing_minicpmo.py`` 与 MiniCPM-o 5.0 byte-identical，processor 类名仍为
    ``MiniCPMOProcessor``，shim 子类名 ``MiniCPMOProcessorVerlShim``。
    """
    return any(base.__name__.startswith("MiniCPMOProcessor") for base in type(processor).__mro__)


def _describe(cls) -> str:
    name = (
        getattr(cls, "__name__", None)
        or getattr(cls, "_actor_name", None)
        or getattr(getattr(cls, "_modified_class", None), "__name__", None)
        or type(cls).__name__
    )
    return f"{name}#{id(cls):x}"


def _worker_class_candidates():
    """Every class an agent-loop actor might resolve the method on."""
    found, problems = [], []
    try:
        from verl.experimental.agent_loop.agent_loop import AgentLoopWorker

        found.append(AgentLoopWorker)
    except Exception as e:
        problems.append(f"AgentLoopWorker import failed: {e!r}")
    try:
        from verl.trainer.ppo.v1.agent_loop_tq import AgentLoopWorkerTQ

        found.append(AgentLoopWorkerTQ)
        modified = getattr(getattr(AgentLoopWorkerTQ, "__ray_metadata__", None), "modified_class", None)
        if modified is not None:
            found.append(modified)
        else:
            problems.append("AgentLoopWorkerTQ exposes no __ray_metadata__.modified_class")
    except Exception as e:
        problems.append(f"AgentLoopWorkerTQ import failed: {e!r}")

    unique, seen = [], set()
    for cls in found:
        if id(cls) in seen:
            continue
        seen.add(id(cls))
        if hasattr(cls, _METHOD_NAME):
            unique.append(cls)
        else:
            problems.append(f"{_describe(cls)} has no {_METHOD_NAME}")
    return unique, problems


def _pristine_method(candidates):
    for lookup in (lambda cls: cls.__dict__.get(_METHOD_NAME), lambda cls: getattr(cls, _METHOD_NAME, None)):
        for cls in candidates:
            fn = lookup(cls)
            if fn is not None and not getattr(fn, _PATCH_FLAG, False):
                return fn
    return None


def apply_minicpmo_mm_inputs_patch(processor) -> bool:
    """Replace ``_compute_multi_modal_inputs`` on every candidate worker class."""
    # 训练侧 prompt 展开独立于 bounds 补丁（各自有开关），先装：它决定训练序列
    # 里的图像 span 长度，bounds 扫描只是把扫描结果写进 multi_modal_inputs。
    apply_train_prompt_expand_patch()

    if os.environ.get(_DISABLE_ENV, "0") == "1":
        print(
            f"{_LOG_PREFIX}: declined, disable switch {_DISABLE_ENV} is on. Upstream's "
            "_compute_multi_modal_inputs stays, which rebuilds inputs from a "
            "skip_special_tokens decode; image_bound/audio_bounds will be empty and no media "
            "embedding reaches the sequence. Text-only runs are unaffected.",
            flush=True,
        )
        return False

    if not _is_minicpmo_processor(processor):
        print(
            f"{_LOG_PREFIX}: declined, {type(processor).__name__} is not MiniCPM-o's processor; "
            "upstream's builder stays in place for it.",
            flush=True,
        )
        return False

    candidates, problems = _worker_class_candidates()
    if not candidates:
        print(
            f"{_LOG_PREFIX}: declined, no agent-loop worker class could be reached "
            f"({'; '.join(problems)}). Multimodal training would be handed empty bounds.",
            flush=True,
        )
        return False

    original = _pristine_method(candidates)
    if original is None:
        print(f"{_LOG_PREFIX}: already installed on {[_describe(c) for c in candidates]}.", flush=True)
        return True

    def _compute_multi_modal_inputs(self, output, input_ids):
        global _first_call_reported
        if self.processor is None or not _is_minicpmo_processor(self.processor):
            return original(self, output, input_ids)
        result = build_minicpmo_multi_modal_inputs(
            self.processor,
            input_ids,
            output.multi_modal_data or {},
            output.mm_processor_kwargs,
        )
        if not _first_call_reported:
            _first_call_reported = True
            shapes = {k: tuple(getattr(v, "shape", ())) or type(v).__name__ for k, v in result.items()}
            print(
                f"{_LOG_PREFIX} builder, first call: dispatched on {_describe(type(self))} "
                f"seq_len={int(input_ids.shape[-1])} built={shapes or '(no media in this sample)'}",
                flush=True,
            )
        return result

    setattr(_compute_multi_modal_inputs, _PATCH_FLAG, True)
    installed = []
    for cls in candidates:
        try:
            setattr(cls, _METHOD_NAME, _compute_multi_modal_inputs)
            installed.append(_describe(cls))
        except Exception as e:
            problems.append(f"{_describe(cls)} rejected the assignment: {e!r}")

    if not installed:
        print(
            f"{_LOG_PREFIX}: declined, no candidate accepted the patch ({'; '.join(problems)}). "
            "Multimodal training would be handed empty bounds.",
            flush=True,
        )
        return False

    print(
        f"{_LOG_PREFIX}: installed on {installed}; bounds are scanned from the training input_ids "
        "instead of a skip_special_tokens decode."
        + (f" Notes: {'; '.join(problems)}" if problems else ""),
        flush=True,
    )
    return True


# ---------------------------------------------------------------------------
# 训练侧 prompt 展开 —— **兜底网**（主路径在 processor 的文本层，见 geometry.py）
#
# 正常情况下这里不会命中：prompt 送进引擎前就已经带 N 个 pad（
# `processor._flatten_messages` → `geometry.render_expanded_image_placeholder`），
# 引擎的 PromptReplacement（target = 未展开的三连串）失配、走恢复路径，
# 回传的 ids 与我们发出去的一样，没有三连串可展开。
#
# 命中即说明有路径绕过了文本层展开（字符串形态的 content 等）。这时至少要把
# 长度补齐：1 个 pad 的 span = 训练看不到图 + 与引擎差 N-1 个 token，正是
# rollout 退化的原始 bug。所以这里保留、并且命中时打警告（不是静默）。
# 形态的取舍（哨兵留不留）见 geometry._DROP_SENTINELS_ENV。
#
# 为什么是 vendor 而不是 wrap：AgentLoopWorkerTQ._agent_loop_postprocess 一边
# 算 score/teacher、一边写 TQ，没有任何中间钩子；要只改「写进训练序列」的那
# 一份 ids，就得在方法体内部动手。改动只有一处（循环开头 mutate
# output.prompt_ids），且插在 _compute_score / _compute_teacher_logprobs **之后**，
# 打分与 teacher 仍然拿到引擎原始 ids。为避免上游改版后我们悄悄改错东西，
# 安装前对原方法做结构锚点断言 + 签名指纹登记（strategy: L2，见
# docs/three_layer_strategy.md）；锚点消失就不装，strict 模式下直接 raise。
# ---------------------------------------------------------------------------

_EXPAND_FLAG = "_verl_qwen36_train_prompt_expand_patch"
_EXPAND_DISABLE_ENV = "MINICPMO_DISABLE_TRAIN_PROMPT_EXPAND"

# 一次性哨兵：证明「这一份」函数体真的被调到了。装上了却不被调用是 L2 补丁
# 最贵的失效形态（见 CLAUDE.md「L2 的敌人是静默失效」），必须留一个可 grep 的物证。
_POSTPROCESS_ENTERED = []

# 我们依赖的上游结构锚点：任一消失即说明上游改了方法体，必须重新对齐。
_POSTPROCESS_ANCHORS = (
    "_compute_multi_modal_inputs(output, input_ids)",
    'field["input_ids"] = input_ids',
    "position_ids = self._compute_position_ids(",
    "await tq.async_kv_batch_put(",
)


def _expand_output_prompt_ids(output) -> bool:
    """就地把 ``output.prompt_ids`` 换成展开后的版本。返回是否真的改了。

    返回 True 表示**兜底网命中**：prompt 绕过文本层展开、引擎原生替换过三连串。
    这不是错误路径，但值得一行警告 —— 它决定了这次对齐用的是「引擎吞不吞哨兵」
    的猜测形态，而不是逐 token 相等的主路径。
    """
    from .geometry import _placeholder_count, expand_image_placeholders

    mmd = output.multi_modal_data or {}
    images = mmd.get("images")
    if images is None:
        # 静默返回 False 是这条链上唯一没有出路的分支：prompt 里还留着三连串，
        # 却没有图像可量尺寸 —— 训练序列于是永远只有 1 个 pad，而此处一声不响。
        # 要么是 multi_modal_data 在 postprocess 前被剥掉了，要么是图片走了另一条
        # 通道（例如已被别处展开/替换）。两条都要有人去查，所以这里必须响亮。
        n_compact = _placeholder_count(list(output.prompt_ids))
        if n_compact:
            print(
                f"{_LOG_PREFIX}: WARNING: prompt still holds {n_compact} unexpanded image "
                "placeholder(s) but output.multi_modal_data carries no images — the image span "
                "cannot be sized, training would read 1 <|image_pad|> per image. Fix the "
                "multi_modal_data plumbing (or the upstream path that drops it) before trusting "
                "the GSPO ratio.",
                flush=True,
            )
        return False
    expanded, n_spans = expand_image_placeholders(output.prompt_ids, images)
    if not n_spans:
        return False
    output.prompt_ids = expanded
    return True


def apply_train_prompt_expand_patch() -> bool:
    """在 ``AgentLoopWorkerTQ._agent_loop_postprocess`` 里展开训练侧图像 span。"""
    if os.environ.get(_EXPAND_DISABLE_ENV, "0") == "1":
        print(
            f"{_LOG_PREFIX}: image-span expansion declined ({_EXPAND_DISABLE_ENV}=1). Training "
            "prompts keep 1 <|image_pad|> per image while the rollout engine expands it to N; "
            "the two sequences will differ in length and GSPO ratios will be noise. Only leave "
            "this on for a text-only run.",
            flush=True,
        )
        return False

    try:
        from verl.trainer.ppo.v1.agent_loop_tq import AgentLoopWorkerTQ as _actor
    except Exception as e:  # noqa: BLE001
        print(f"{_LOG_PREFIX}: train prompt expand skipped, AgentLoopWorkerTQ unreachable: {e!r}", flush=True)
        return False

    # Ray @ray.remote 把类包成 ActorClass，真正的类在 __ray_metadata__.modified_class。
    targets = []
    try:
        targets.append(_actor.__ray_metadata__.modified_class)
    except Exception:  # noqa: BLE001
        pass
    try:
        from verl.experimental.agent_loop.agent_loop import AgentLoopWorker
        targets.append(AgentLoopWorker)
    except Exception:  # noqa: BLE001
        pass
    if not targets:
        print(f"{_LOG_PREFIX}: train prompt expand skipped, no class to patch.", flush=True)
        return False

    pristine = None
    for cls in targets:
        fn = cls.__dict__.get("_agent_loop_postprocess")
        if fn is not None and not getattr(fn, _EXPAND_FLAG, False):
            pristine = fn
            break
    if pristine is None:
        print(f"{_LOG_PREFIX}: train prompt expand already installed.", flush=True)
        return True

    import inspect

    source = inspect.getsource(pristine)
    missing = [a for a in _POSTPROCESS_ANCHORS if a not in source]
    if missing:
        # 结构变了：宁可不装，也不要在错误的版本上改错地方。strict 由 _record 兜。
        print(
            f"{_LOG_PREFIX}: train prompt expand NOT installed — upstream "
            f"_agent_loop_postprocess no longer contains {missing}. Training sequences would "
            "silently keep the unexpanded image span (see geometry.py).",
            flush=True,
        )
        from ... import _patchkit as _pk

        return _pk._record(
            "qwen36_train_prompt_expand",
            "verl.trainer.ppo.v1.agent_loop_tq.AgentLoopWorkerTQ._agent_loop_postprocess",
            "verl-omni TQ v1 agent loop",
            False,
            reason=f"missing anchors {missing}",
        )

    async def _agent_loop_postprocess(self, output, validate, **kwargs):
        """上游 AgentLoopWorkerTQ._agent_loop_postprocess 的等体拷贝，仅加一处展开。

        与 upstream 唯一的差别是循环开头的 ``_expand_output_prompt_ids(output)``：
        它把 ``output.prompt_ids`` 换成与 rollout 等长的版本，于是
        ``prompts`` / ``input_ids`` / ``position_ids`` / ``prompt_len`` tag /
        ``routed_experts`` 对齐长度全部一致。改动位置在
        ``_compute_score`` / ``_compute_teacher_logprobs`` 之后，所以打分模型和
        teacher 拿到的仍是引擎原始 ids（GenRM 不认识 481 个 <|image_pad|>）。
        """
        import torch
        import transfer_queue as tq  # 上游是模块级 import，vendored 到本模块得自己带
        from verl.utils.tensordict_utils import list_of_dict_to_tensordict

        # 一次性物证：这一份 vendored 函数体到底有没有被调到。没有这一行，
        # 下一次排查又会掉进「装了 25 次、诊断 0 行，却说不出为什么」的坑。
        if not _POSTPROCESS_ENTERED:
            _POSTPROCESS_ENTERED.append(1)
            print(f"{_LOG_PREFIX}: VENDORED postprocess body entered (first call, pid={os.getpid()}).", flush=True)

        uid, session_id = kwargs["uid"], kwargs["session_id"]
        outputs = output if isinstance(output, list) else [output]
        if not outputs:
            print(f"{_LOG_PREFIX}: empty output for prompt {uid}_{session_id}", flush=True)
            return

        await self._compute_score(outputs, kwargs=kwargs)

        final_output = outputs[-1]
        await self._compute_teacher_logprobs(
            final_output,
            prompt_ids=final_output.prompt_ids,
            response_ids=final_output.response_ids,
            validate=validate,
            sample_kwargs=kwargs,
        )

        if final_output.reward_score is not None:
            for output in outputs[:-1]:
                output.reward_score = final_output.reward_score
                output.extra_fields["reward_extra_info"] = final_output.extra_fields["reward_extra_info"]

        keys, fields, tags = [], [], []
        for i, output in enumerate(outputs):
            # 诊断：**展开前**的 grounding。字面 ``<image>`` / 没展开的三连串只在
            # 展开之前看得见 —— 展开之后它们必然消失，而「展开号令到底有没有生效」
            # 正是幻觉的第一嫌疑。所以要在这里先取一份，别等展开完再看。
            grounding_in = _grounding_line(output.prompt_ids) if _diag_enabled() else None

            # —— 本包唯一改动：把图像 span 展开到与 rollout 一致（兜底网）——
            if _expand_output_prompt_ids(output):
                print(
                    f"{_LOG_PREFIX}: WARNING: fallback image-span expansion fired for "
                    f"uid={uid} session={session_id} — this prompt bypassed the text-layer "
                    f"expansion in processor._flatten_messages, so its alignment rests on the "
                    f"engine-native form (see geometry._DROP_SENTINELS_ENV). "
                    f"→ prompt_len={len(output.prompt_ids)}",
                    flush=True,
                )
            if _diag_enabled():
                # 一条 rollout 一行。三个判据合在一行里，是为了能直接 grep 一个
                # uid 把「看不看得见图 / 是不是复读 / 有没有被截断」一次看全，
                # 而不是像现在这样靠人去比对三份不同的日志。
                _resp = list(output.response_ids)
                parts = [
                    f"[rollout-diag] {uid}_{session_id}_{i}",
                    f"grounding_in={grounding_in}",
                    f"grounding_out={_grounding_line(output.prompt_ids)}",
                    f"prompt_len={len(output.prompt_ids)} resp_len={len(_resp)}",
                ]
                # resp_len 打满上限、且末尾不是 EOS，就是「在写出最终答案之前被截断」
                # 的判据。EOS 拿不到时不猜，直接省略这一段。
                _eos = getattr(getattr(self, "tokenizer", None), "eos_token_id", None)
                if _resp and _eos is not None:
                    # eos_token_id 也可能是列表（多 eos 的 ckpt）。直接 == 比会永远
                    # 得到 False，那就变成了一个反向的「疑似截断」告警。
                    _eos_set = set(_eos) if isinstance(_eos, (list, tuple, set)) else {_eos}
                    parts.append(f"eos_hit={'True' if _resp[-1] in _eos_set else 'False'}")
                parts.append(_repeat_line(_resp) or "repeat=none")
                print(" ".join(parts), flush=True)

            prompts = torch.tensor(output.prompt_ids, dtype=torch.int64)
            responses = torch.tensor(output.response_ids, dtype=torch.int64)
            input_ids = torch.cat([prompts, responses], dim=0)
            attention_mask = torch.ones_like(input_ids, dtype=torch.int64)
            # 标出这是**训练侧**那一次 multi_modal_inputs 构造。同一个
            # ``_compute_multi_modal_inputs`` 还有第二个调用点（上游 ``_compute_score``，
            # 早于本展开），那里的 ids 按设计就是引擎回传的紧凑形态，扫界必须宽容；
            # 这里的不宽容 —— 到这一步 prompt 早已不是原样，若三连串还在，说明兜底
            # 展开没生效，训练序列真的只有 1 个 pad，必须抛（见 _ids_for_bounds）。
            _TRAIN_PHASE.append(1)
            try:
                multi_modal_inputs = self._compute_multi_modal_inputs(output, input_ids)
            finally:
                _TRAIN_PHASE.pop()
            position_ids = self._compute_position_ids(
                input_ids.unsqueeze(0), attention_mask.unsqueeze(0), multi_modal_inputs
            ).squeeze(0)

            keys.append(f"{uid}_{session_id}_{i}")
            field = output.as_dict()
            field.update(kwargs)
            field.pop("multi_modal_data", None)
            field["loss_mask"] = field["response_mask"]
            field["input_ids"] = input_ids
            field["position_ids"] = position_ids
            field["multi_modal_inputs"] = multi_modal_inputs
            fields.append(field)
            prompt_len, response_len = field["prompts"].size(0), field["responses"].size(0)
            tags.append(
                {
                    "status": "success",
                    "prompt_len": prompt_len,
                    "response_len": response_len,
                    "seq_len": prompt_len + response_len,
                    "global_steps": kwargs["global_steps"],
                    "min_global_steps": field["extra_fields"].get("min_global_steps"),
                    "max_global_steps": field["extra_fields"].get("max_global_steps"),
                }
            )

        await tq.async_kv_batch_put(
            keys=keys,
            fields=list_of_dict_to_tensordict(fields),
            tags=tags,
            partition_id="train" if not validate else "val",
        )

    setattr(_agent_loop_postprocess, _EXPAND_FLAG, True)
    installed = []
    for cls in targets:
        if getattr(getattr(cls, "_agent_loop_postprocess", None), _EXPAND_FLAG, False):
            continue
        try:
            setattr(cls, "_agent_loop_postprocess", _agent_loop_postprocess)
            installed.append(cls.__name__)
        except Exception as e:  # noqa: BLE001
            print(f"{_LOG_PREFIX}: {cls.__name__} rejected postprocess patch: {e!r}", flush=True)

    if not installed:
        print(f"{_LOG_PREFIX}: train prompt expand NOT installed on any class.", flush=True)
        return False

    from ... import _patchkit as _pk

    # 「装了」不等于「跑了」。2026-10-10 那次挂起的 run 里这行 prints 出现 25 次，
    # 但同一个循环里的 [rollout-diag]（默认开、全仓库无人设过开关）出现 0 次，
    # 而同循环内的 [train-bounds] 出现 32 次 —— 说明正在跑的
    # _agent_loop_postprocess 不是这一份，本模块的展开兜底网整段没生效。
    # 因此这里把「本进程的诊断开关状态」一并打出来，配合函数体首行的
    # `vendored ... entered` 一行，下一次 run 可以直接二分：
    #   entered 有 + rollout-diag 无 → 开关被关了；
    #   entered 无                   → 补丁挂在了一条没人调用的方法上。
    print(
        f"{_LOG_PREFIX}: train prompt expand installed on {installed} "
        f"(sig={_pk._signature_fingerprint(pristine)}, "
        f"diag={'on' if _diag_enabled() else 'OFF'}).",
        flush=True,
    )
    return _pk._record(
        "qwen36_train_prompt_expand",
        "verl.trainer.ppo.v1.agent_loop_tq.AgentLoopWorkerTQ._agent_loop_postprocess",
        "verl-omni TQ v1 agent loop",
        True,
        signature_fp=_pk._signature_fingerprint(pristine),
    )


# _IMAGE_TOKEN_IDS = [248078, 248056, 248077]
# _VIDEO_TOKEN_IDS = [248057]
# 音频 bounds 只扫描 <|audio_start|> (248070) 和 <|audio_pad|> (248076)
# 不扫描 248071 (<|audio_end|>)——单个 end token 会被扫成长度1的碎片 span
# 也不扫描 248077/248096——这些不是 audio placeholder
# _AUDIO_TOKEN_IDS = [248070, 248076]

def _flatten_and_concat_tensors(item):
    """递归展平嵌套的 list/tuple 并安全拼接为单个 Tensor"""
    if item is None:
        return None
    if isinstance(item, torch.Tensor):
        return item
    if isinstance(item, (list, tuple)):
        flattened = []
        def _collect(x):
            if isinstance(x, torch.Tensor):
                flattened.append(x)
            elif isinstance(x, (list, tuple)):
                for sub in x:
                    _collect(sub)
        _collect(item)
        if not flattened:
            return None
        if len(flattened) == 1:
            return flattened[0]
        # 优先使用 cat 拼在 batch 维，若形状一致再尝试 stack
        try:
            return torch.cat(flattened, dim=0)
        except Exception:
            return torch.stack(flattened, dim=0)
    return item


def build_minicpmo_multi_modal_inputs(processor, input_ids, multi_modal_data, mm_processor_kwargs=None):
    from collections import Counter
    # 一次 tolist() 同时喂 Counter 和 grounding 判据：把张量直接交给判据会走
    # 逐元素 int()，在 NPU 上是几千次设备同步。
    ids_list = input_ids.tolist()
    c = Counter(ids_list)
    print(f"[train-bounds] len={len(input_ids)} "
          f"248078={c.get(248078,0)} 248056={c.get(248056,0)} 248077={c.get(248077,0)} "
          f"248070={c.get(248070,0)} 248071={c.get(248071,0)} 248076={c.get(248076,0)} "
          f"248053={c.get(248053,0)} 248054={c.get(248054,0)} "
          f"grounding={_grounding_line(ids_list)}", flush=True)
    images = multi_modal_data.get("images") or None
    audios = multi_modal_data.get("audios") or None
    videos = multi_modal_data.get("videos") or None
    if images is None and audios is None and videos is None:
        return {}

    _require_media_entrypoints(processor, images, audios)

    kwargs = dict(mm_processor_kwargs or {})
    inputs = {}
    ids = input_ids.squeeze(0)

    if images is not None:
        image_kwargs = {}
        if "max_slice_nums" in kwargs:
            image_kwargs["max_slice_nums"] = kwargs["max_slice_nums"]

        # Qwen3.6-whisper 用 Qwen3-VL 的 ViT 视觉塔（patch_size=16, temporal_patch_size=2）。
        # MiniCPMOProcessor.process_image 用 SigLIP 格式（patch_size=14, reshape_by_patch）——不兼容。
        # 修复：直接用 Qwen2VLImageProcessor（transformers 内置）处理图像，
        # 与 Qwen3.5-VL 推理侧完全一致。
        #
        # 处理器必须带引擎同款 pixel 预算（min 65536 / max 16777216），所以构造
        # 收敛到 geometry.build_q36_image_processor() 这一个点：默认预算是
        # 56*56 / 28*28*1280，会让同一张原图 resize 出不同的 grid_thw，进而
        # 训练侧 vision token 数与 rollout 侧不等。详见 geometry.py。
        from .geometry import build_q36_image_processor, flatten_images

        images_list = flatten_images(images)

        try:
            result = build_q36_image_processor().preprocess(images=images_list, return_tensors="pt")

            pv = result.get("pixel_values")
            if pv is not None:
                inputs["pixel_values"] = pv  # (num_patches, 1536)

            gthw = result.get("image_grid_thw")
            if gthw is not None:
                inputs["image_grid_thw"] = gthw  # (N, 3)

            print(f"[verl-omni] Qwen3-VL image processing: {len(images_list)} images, "
                  f"pixel_values shape={inputs.get('pixel_values', torch.empty(0)).shape}, "
                  f"grid_thw={inputs.get('image_grid_thw', None)}", flush=True)
        except Exception as e:
            # 不再回落到 MiniCPMOProcessor.process_image：那是 SigLIP 几何
            # （patch 14 + tgt_sizes），与 Qwen3-VL 视觉塔的 pixel_values 布局
            # （patch 16 + image_grid_thw）不是同一套东西。fallback 一旦触发，
            # pixel_values 形状看着合理但语义全错，训练会安静地学一个坏视觉塔
            # —— 这正是本模块要消灭的失效形态，所以直接抛。
            raise RuntimeError(
                f"Qwen3-VL image processing failed for {len(flatten_images(images))} image(s): "
                f"{e!r}. Refusing to fall back to the SigLIP (MiniCPMOProcessor.process_image) "
                "layout: it is incompatible with this checkpoint's Qwen3-VL vision tower, and the "
                "mismatch would not surface until the loss curve does."
            ) from e

    if audios is not None:
        sampling_rate = int(kwargs.get("sampling_rate", 16000))
        audio_list = audios if isinstance(audios, list) else [audios]
        audio_features, audio_feature_lens, _ = processor.audio_feature_extract(
            audios=audio_list,
            sampling_rate=sampling_rate,
        )
        if len(audio_features):
            # 解包到 per-sample 形状，避免多余的 Batch 维
            inputs["audio_features"] = audio_features[0] if len(audio_features) == 1 else audio_features
            inputs["audio_feature_lens"] = audio_feature_lens[0] if len(audio_feature_lens) == 1 else audio_feature_lens

    bounds = _scan_bounds_by_token_id(_ids_for_bounds(ids, images),
                                     image_grid_thw=inputs.get("image_grid_thw"),
                                     video_grid_thw=inputs.get("video_grid_thw"))
    # 始终生成 image_bound — verl 的 extract_multi_modal_inputs 用 has_image_bound
    # 决定是否对 audio_bounds 等 list 类型走 torch.cat。如果 batch 内混合了
    # 有图片和无图片的样本，micro-batch 可能只含 audio 样本（无 image_bound），
    # 导致 has_image_bound=False，audio_bounds（list）走 torch.cat 崩溃。
    # 生成空 image_bound 确保 has_image_bound=True。
    if images is not None:
        inputs["image_bound"] = bounds["image_bound"]
    else:
        inputs["image_bound"] = torch.zeros((0, 2), dtype=torch.long)
    if audios is not None:
        inputs["audio_bounds"] = bounds["audio_bounds"]
    if videos is not None:
        inputs["video_bound"] = bounds.get("video_bound")

    _assert_bounds_agree(inputs, images, audios, videos)
    return inputs

def _ids_for_bounds(ids, images):
    """扫 image_bound 之前，把**紧凑形态**的图像 span 在本地展开。

    为什么需要这一层：本函数在 ``_compute_score`` 里还会被调用一次，而那时
    ``output.prompt_ids`` 是引擎**回传**的版本 —— 如果文本层展开没命中（prompt
    里仍是 ``<|vision_start|><|image_pad|><|vision_end|>`` 三连串），引擎会走它
    自己的原生替换，回传的 ids 里每个图像 span 只有 1 个 pad。此时按原样扫界会
    得到 ``span=1`` 对 ``image_grid_thw`` 展开出的 N（180/481/2560），
    ``_assert_bounds_agree`` 直接抛 —— 而抛出点在 postprocess 的**兜底展开之前**
    （``_compute_score`` 在 body 前段），于是整条样本被丢掉、兜底网永远跑不到，
    训练侧从头到尾没展开过。这正是「训练看不到图 + GSPO ratio 变噪声」的原始 bug。

    所以：媒体数 == 三连串数时，先用 ``geometry.expand_image_placeholders``（与
    兜底网**同一个**函数，保证两处展开结果按构造一致）算出展开后的 ids，用它扫界。
    这样 ``image_bound`` 的 span 长度必然等于 ``vision_tokens_for_grid``，断言恒真。
    本函数只影响**扫界用的副本**，不改 ``input_ids``：它已经交上去算
    ``position_ids`` 了，改动它反而会让同一 batch 里两条路径不一致。

    仍然**响亮**：命中一次就打印一行，说明这一批样本走的是「引擎吞不吞哨兵未知」
    的猜测形态，而不是逐 token 相等的主路径（见 ``geometry._DROP_SENTINELS_ENV``）。
    媒体数与三连串数对不上、或没有图像时原样返回，让 ``_assert_bounds_agree``
    继续作为唯一的 fail-fast 出口。

    **训练侧不宽容**（``_TRAIN_PHASE`` 非空）：那一次调用的 ids 在兜底展开之后，
    三连串若还在就是真故障，展开扫界副本只会把「散错槽位」变成静默错误，所以
    这里只打印一行指明原因，原样返回让 ``_assert_bounds_agree`` 抛。
    """
    global _compact_span_recovered, _compact_span_reported

    if images is None or os.environ.get("MINICPMO_DISABLE_IMAGE_EXPAND", "0") == "1":
        return ids

    ids_list = ids.view(-1).tolist()

    if _TRAIN_PHASE:
        from .geometry import _placeholder_count

        n_compact = _placeholder_count(ids_list)
        if n_compact:
            print(
                f"{_LOG_PREFIX}: BUG — training-side ids still hold {n_compact} unexpanded "
                f"image placeholder(s) (len={len(ids_list)}); the fallback expansion "
                "(_expand_output_prompt_ids) did not fire for this sample, so the training "
                "sequence keeps 1 <|image_pad|> per image. Refusing to fabricate bounds for it; "
                "expect the bound-mismatch error below. Check that output.multi_modal_data "
                "still carries images at postprocess time.",
                flush=True,
            )
        return ids

    from .geometry import expand_image_placeholders

    try:
        expanded, n_spans = expand_image_placeholders(ids_list, images)
    except RuntimeError:
        # 三连串数与媒体数不一致等：交回给 _assert_bounds_agree 报（那里的信息更全，
        # 且带 MINICPMO_ALLOW_MM_BOUND_MISMATCH 的对照实验出口）。
        return ids
    if not n_spans:
        return ids

    _compact_span_recovered += 1
    if not _compact_span_reported:
        _compact_span_reported = True
        print(
            f"{_LOG_PREFIX}: recovered {n_spans} compact image span(s) for bounds scanning "
            f"(len {len(ids_list)} -> {len(expanded)}); prompt reached the train side still "
            "holding <|vision_start|><|image_pad|><|vision_end|>, i.e. the engine expanded it "
            "natively. Alignment now rests on geometry.expand_image_placeholders, not on "
            f"token-for-token equality with the engine; see {_LOG_PREFIX} + "
            "geometry._DROP_SENTINELS_ENV.",
            flush=True,
        )
    return expanded


def _require_media_entrypoints(processor, images, audios):
    """Fail with an explanation if the processor lacks the text-independent entry points."""
    missing = [
        name
        for name, needed in (("process_image", images is not None), ("audio_feature_extract", audios is not None))
        if needed and not hasattr(processor, name)
    ]
    if missing:
        raise AttributeError(
            f"{type(processor).__name__} has no {missing}. This builder needs the processor's "
            "text-independent media entry points, because the whole point is to avoid re-deriving "
            "text: upstream's _compute_multi_modal_inputs rebuilds inputs from a "
            "skip_special_tokens decode, which strips the sentinels image_bound/audio_bounds are "
            "scanned from and yields empty bounds with no error. Set {_DISABLE_ENV}=1 to take the "
            "(silently wrong) upstream path anyway."
        )



def _scan_bounds_by_token_id(ids, image_grid_thw=None, video_grid_thw=None):
    """Locate only the media embedding positions in the actual input tokens.

    Native images contain bare image_pad spans. Per-image grid_thw determines
    the span length, allowing adjacent images without text delimiters. Legacy
    vision sentinels are skipped. Audio bounds exclude audio_start/audio_end.
    Image/video bounds are tensors; audio bounds retain the processor list format."""
    import torch

    from .geometry import (
        AUDIO_END_TOKEN_ID,
        AUDIO_START_TOKEN_ID,
        IMAGE_TOKEN_ID,
        VIDEO_TOKEN_ID,
        VISION_END_TOKEN_ID,
        VISION_START_TOKEN_ID,
    )

    # 既接受张量也接受 list：紧凑形态恢复时会拿 geometry 展开出来的 list 直接进来，
    # 再包一层 torch.tensor 既多一次拷贝又要在 NPU 上多一次同步。
    ids_list = list(ids) if isinstance(ids, (list, tuple)) else ids.view(-1).tolist()
    n = len(ids_list)

    image_pairs = []
    video_pairs = []
    audio_pairs = []
    grids = {IMAGE_TOKEN_ID: iter([] if image_grid_thw is None else image_grid_thw.tolist()),
             VIDEO_TOKEN_ID: iter([] if video_grid_thw is None else video_grid_thw.tolist())}

    i = 0
    while i < n:
        tid = ids_list[i]
        if tid in (IMAGE_TOKEN_ID, VIDEO_TOKEN_ID):
            grid = next(grids[tid], None)
            if grid is None:
                j = i + 1
                while j < n and ids_list[j] == tid:
                    j += 1
            else:
                t, h, w = grid
                j = i + int(t * h * w // 4)
                if j > n or any(token != tid for token in ids_list[i:j]):
                    raise ValueError("Vision pad span is shorter than its grid_thw")
            (image_pairs if tid == IMAGE_TOKEN_ID else video_pairs).append([i, j])
            i = j
        elif tid == AUDIO_START_TOKEN_ID:
            start = i + 1
            j = start
            while j < n and ids_list[j] != AUDIO_END_TOKEN_ID:
                j += 1
            if j > start:
                audio_pairs.append([start, j])
            i = j + 1 if j < n else n
        else:
            i += 1

    def _pairs_to_tensor(pairs):
        if pairs:
            return torch.tensor(pairs, dtype=torch.long)
        return torch.zeros((0, 2), dtype=torch.long)

    # audio_bounds 必须是 list of [[s, e]]（每个样本一个 pair 列表），不是
    # tensor (N, 2)：get_omni_embedding 做 ``for embs, bound in zip(embs, bounds)``，
    # bound 若退化成 0-dim tensor，``bound[0]`` 直接 TypeError。
    return {
        "image_bound": _pairs_to_tensor(image_pairs),
        "audio_bounds": [audio_pairs] if audio_pairs else [],
        "video_bound": _pairs_to_tensor(video_pairs),
    }

def _batch_counts(items):
    """``multi_modal_data`` 里某个模态的**叶子**条目数。

    与 ``geometry.flatten_images`` 同一口径：嵌套 list（如 ``[[img1, img2]]``）
    要数叶子，否则会同一条样本被数成 1 而 span 有 2 个，守卫误报。张量按首维。
    """
    if items is None:
        return 0
    if isinstance(items, (list, tuple)):
        total = 0
        for sub in items:
            total += _batch_counts(sub) if isinstance(sub, (list, tuple)) else (0 if sub is None else 1)
        return total
    shape = getattr(items, "shape", None)
    if shape is not None:
        return int(shape[0])
    return 1


def _assert_bounds_agree(inputs, images, audios, videos):
    """媒体数 == span 数，且每个 span 长度 == 该媒体的 vision/audio token 数。

    **这里是 fail-fast，不是 warning。** 数量对不上时 ``get_vllm_embedding``
    会把 vision embedding scatter 到错误的槽位（或者一个都 scatter 不进去），
    训练照跑、loss 照降，但策略在学一个看不到图的目标 —— RL 的失效形态是
    「数字慢慢不对」，比崩溃贵得多（见 CLAUDE.md 陷阱 #3）。所以默认直接抛。

    修好几何之后这里应当恒为真；为真说明 rollout 与 training 的 prompt 完全
    对齐。要跑对照实验（明知不对仍要继续）时设
    ``MINICPMO_ALLOW_MM_BOUND_MISMATCH=1``。
    """
    global _mismatch_reported

    from .geometry import vision_tokens_for_grid

    problems = []

    image_bound = inputs.get("image_bound")
    n_images = _batch_counts(images)
    if n_images and image_bound is not None:
        if len(image_bound) != n_images:
            problems.append(
                f"{n_images} image(s) in multi_modal_data but {len(image_bound)} image span(s) "
                "in the training input_ids"
            )
        else:
            grid = inputs.get("image_grid_thw")
            if grid is not None and len(grid) == len(image_bound):
                for k, (bound, g) in enumerate(zip(image_bound.tolist(), grid)):
                    span = int(bound[1]) - int(bound[0])
                    want = vision_tokens_for_grid(g)
                    if span != want:
                        problems.append(
                            f"image span #{k} is {span} tokens but image_grid_thw {g.tolist()} "
                            f"expands to {want} vision tokens"
                        )

    audio_bound = inputs.get("audio_bounds")
    n_audios = _batch_counts(audios)
    if n_audios and audio_bound is not None:
        if len(audio_bound) != n_audios:
            problems.append(
                f"{n_audios} audio clip(s) in multi_modal_data but {len(audio_bound)} audio "
                "bound entr(y/ies) in the training input_ids"
            )

    video_bound = inputs.get("video_bound")
    n_videos = _batch_counts(videos)
    if n_videos and video_bound is not None and len(video_bound) != n_videos:
        problems.append(
            f"{n_videos} video(s) in multi_modal_data but {len(video_bound)} video span(s) "
            "in the training input_ids"
        )

    if not problems:
        return

    detail = " | ".join(problems)
    if os.environ.get("MINICPMO_ALLOW_MM_BOUND_MISMATCH", "0") == "1":
        if not _mismatch_reported:
            _mismatch_reported = True
            print(f"{_LOG_PREFIX} bound mismatch tolerated (MINICPMO_ALLOW_MM_BOUND_MISMATCH=1): {detail}", flush=True)
        return

    raise RuntimeError(
        f"{_LOG_PREFIX} bound mismatch: {detail}. Media would be scattered into the wrong slots "
        "(or dropped) while training keeps running. If the image span was not expanded on the "
        "training side, check that apply_train_prompt_expand_patch() is installed and that the "
        "agent-loop postprocess path in use is covered. Set MINICPMO_ALLOW_MM_BOUND_MISMATCH=1 "
        "only for a deliberate control experiment."
    )
