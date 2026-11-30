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
"""Processor fallback for MiniCPM-o 5.0.

Why a fallback is needed
------------------------
``verl.utils.tokenizer.hf_processor`` recognises a fixed list of processor
classes (``verl/utils/tokenizer/tokenizer.py:205-231``)::

    match processor.__class__.__name__:
        case "Qwen2VLProcessor":   ...
        case "Qwen2_5_VLProcessor": ...
        case "Qwen3VLProcessor":   ...
        case "Glm4vProcessor":     ...
        case "MllamaProcessor":    pass
        case "Gemma4Processor":    ...
        case _:
            raise ValueError(f"Unsupported processor type: {processor.__class__.__name__}")

V0-3 measured this checkpoint's processor class as ``MiniCPMOProcessor``, which
falls through to ``case _``.  The ``ValueError`` is then swallowed by the
enclosing ``except Exception`` -- the function sets ``processor = None`` and
emits a single ``warnings.warn``.  So ``hf_processor`` **always** returns None
for MiniCPM-o, and it does so quietly.

Downstream that means ``OmniModelConfig.get_processor()``
(``verl_omni/workers/config/omni/model.py:189``) falls back to the *tokenizer*.
Text-only RL survives that -- ``RLHFDataset`` takes its no-processor branch and
tokenises with ``tokenizer.apply_chat_template`` -- but any row carrying an
``images`` / ``videos`` / ``audios`` column trips
``RLHFDataset._build_messages``'s ``assert self.processor is not None``.

The precedent is ``patch_hf_processor_for_qwen3_omni``
(``verl_omni/models/transformers/qwen3_omni_thinker.py:118``), which wraps
``hf_processor`` globally.  This module deliberately does **not** monkey-patch:
for the omni path, ``configure_processor`` is the single call site that matters
(``main_omni.py:174`` returns ``omni_model_config.get_processor()``, which is
populated from ``adapter_cls.configure_processor`` at
``workers/config/omni/model.py:186``).  Building the processor there keeps the
blast radius to MiniCPM-o runs instead of every model in the process.

Position ids for Qwen3.6
-----------------------
Although the processor class is MiniCPMOProcessor, this checkpoint's model is
Qwen3.5 and uses grid M-RoPE, not MiniCPM's canvas positions. configure_processor
binds position_ids.get_rope_index so verl emits [text,T,H,W] positions. Leaving
it unbound gives images flat 1D training positions while rollout uses T/H/W.

What IS bound, since V3 run 2: the chat template
------------------------------------------------
``AutoProcessor.from_pretrained`` returns a ``MiniCPMOProcessor`` whose
``chat_template`` is None -- the template lives in the *tokenizer*, not in a
``chat_template.json`` next to the processor.  That is fatal in a way that only
shows up 500 lines into a run::

    rl_dataset.py:214 in doc2len -> processor.apply_chat_template(...)
    ValueError: Cannot use apply_chat_template because this processor does not
                have a chat template.

``doc2len`` catches it, prints "Error processing one of the samples,
skipping..." and returns ``max_prompt_length + 1``, so **every** row is filtered
out as too long and the dataset silently empties (measured 2026-08-29 14:26,
7473/7473 rows).  ``_ensure_chat_template`` copies the tokenizer's template onto
the processor, which is the same template ``tokenizer.apply_chat_template``
would have used on the no-processor branch -- so prompt rendering is unchanged,
the processor just stops throwing.
"""

import logging
import os

logger = logging.getLogger(__name__)

_EXPECTED_PROCESSOR_CLASS = "MiniCPMOProcessor"

from verl_omni_ext.models.qwen3_6_whisper import apply_qwen36_vllm_prompt_updates_patch
apply_qwen36_vllm_prompt_updates_patch()

def _provenance() -> str:
    """Which copy of this file is running, and how old it is.

    Pitfall 22 has now cost three separate investigations: the training machine
    imports verl-omni from a different tree than the one the code is written in,
    so "I fixed that" and "the fix ran" are independent facts.  Every log line
    this module emits about a failure carries the answer, so the next reader
    never has to ask.
    """
    try:
        import datetime
        import os

        mtime = datetime.datetime.fromtimestamp(os.path.getmtime(__file__)).strftime("%Y-%m-%d %H:%M")
        return f"{__file__} (mtime {mtime})"
    except Exception:
        return __file__


def _ensure_chat_template(processor, model_path: str, trust_remote_code: bool) -> str:
    """Give the processor a chat template, taking the tokenizer's if it has none.

    ``transformers.ProcessorMixin.apply_chat_template`` reads ``self.chat_template``
    and raises ``ValueError: Cannot use apply_chat_template because this processor
    does not have a chat template`` when it is None.

    **Where this checkpoint actually keeps its template (V0-10, measured).**
    Not where the first version of this function assumed:

    ===========================  ==========  ==============================
    ``chat_template.json``       absent      the file processors look for
    ``chat_template.jinja``      **present** the file tokenizers look for
    ``tokenizer_config.json``    present, but **no** ``chat_template`` key
    ===========================  ==========  ==============================

    So the split is by *file*, not by "the processor forgot".  The tokenizer
    renders fine (V0-11 section 1b) and the processor cannot, on the same
    checkpoint, for that reason alone.  ``chat_template.jinja`` is therefore read
    off disk as a last resort: it is the file that definitely exists, and going
    through ``AutoTokenizer`` to reach it costs a full tokenizer load.

    Also attaches ``.tokenizer`` if it is missing, because ``doc2len`` calls
    ``processor.tokenizer(text=...)`` right after ``apply_chat_template``
    (``rl_dataset.py:222``) -- one missing attribute there produces the same
    silent empty dataset.

    Returns:
        Where the template came from -- ``"native"``, ``"processor.tokenizer"``,
        ``"AutoTokenizer"``, ``"chat_template.jinja"`` -- or ``"missing"``.
        The caller does not branch on this; it is logged, and the real check is
        ``_rejects_doc2len``.
    """
    if getattr(processor, "chat_template", None):
        return "native"

    source = "processor.tokenizer"
    tokenizer = getattr(processor, "tokenizer", None)
    template = getattr(tokenizer, "chat_template", None) if tokenizer is not None else None

    if not template:
        source = "AutoTokenizer"
        try:
            from transformers import AutoTokenizer

            loaded = AutoTokenizer.from_pretrained(model_path, trust_remote_code=trust_remote_code)
        except Exception as e:
            logger.warning(
                "Could not load a tokenizer from %s to source a chat template: %s: %s",
                model_path,
                type(e).__name__,
                e,
            )
            loaded = None
        if loaded is not None:
            template = getattr(loaded, "chat_template", None)
            if getattr(processor, "tokenizer", None) is None:
                # doc2len needs this one line later; without it the failure looks
                # identical to a missing template.
                processor.tokenizer = loaded

    if not template:
        source = "chat_template.jinja"
        try:
            import os

            jinja = os.path.join(model_path, "chat_template.jinja")
            if os.path.exists(jinja):
                with open(jinja, encoding="utf-8") as fh:
                    template = fh.read()
        except Exception as e:
            logger.warning("Could not read chat_template.jinja from %s: %s: %s", model_path, type(e).__name__, e)

    if not template:
        return "missing"

    processor.chat_template = template
    return source


# doc2len's two calls, verbatim (rl_dataset.py:214 and :222).  Anything that
# throws here throws there, and there it is swallowed.
_SMOKE_MESSAGES = [{"role": "user", "content": "ping"}]


def _rejects_doc2len(processor) -> str:
    """Do what ``doc2len`` does; return why it failed, or "" if it works.

    **Why an attribute check is not enough.**  V0-10 (2026-08-29, real
    checkpoint) reported ``chat_template : None`` on a processor that
    ``_ensure_chat_template`` had just been asked to fix.  Whatever the reason --
    a stale copy of this file on the training machine (pitfall 22), or a
    transformers version whose ``apply_chat_template`` resolves the template from
    somewhere other than ``self.chat_template`` -- the lesson is the same as
    pitfall 33: **verify the guess by doing the actual thing**, not by reading an
    attribute that is merely correlated with it.

    So this calls the exact two lines ``doc2len`` calls.  If they work here they
    work there; if they do not, we hand back None and let the tokenizer branch
    take over, which is what text-only training wanted anyway.  The alternative
    -- returning a processor that throws on every row -- costs a full 16-card
    launch to diagnose, because ``rl_dataset.py:241`` turns it into
    ``filter dataset len: 0`` with no message naming the cause.
    """
    try:
        raw = processor.apply_chat_template(_SMOKE_MESSAGES, add_generation_prompt=True, tokenize=False)
    except Exception as e:
        return f"processor.apply_chat_template raised {type(e).__name__}: {e} (rl_dataset.py:214)"
    if not isinstance(raw, str) or not raw:
        return f"processor.apply_chat_template returned {type(raw).__name__} {raw!r}, expected a non-empty str"

    tokenizer = getattr(processor, "tokenizer", None)
    if tokenizer is None:
        return "processor has no .tokenizer (rl_dataset.py:222 calls processor.tokenizer(text=...))"
    try:
        ids = tokenizer(text=raw, add_special_tokens=False, return_attention_mask=False)["input_ids"]
    except Exception as e:
        return f"processor.tokenizer(text=...) raised {type(e).__name__}: {e} (rl_dataset.py:222)"
    if not len(ids):
        return "processor.tokenizer returned 0 input_ids for a non-empty prompt"
    return ""


"""Placeholder literals, and the one asymmetry between the two consumers.

``(<image>./</image>)`` / ``<audio>./</audio>`` are what ModelBest's own
inference script writes into the flattened message text
(``MiniCPM/minicpmo5-infer_trans_orig.py:25-110``), so they are the strings this
checkpoint was actually driven with.

The two sides do not agree on the parentheses, and it is worth writing down
because it is invisible until it costs a run:

============================  ======================================
HF ``_convert_omni_to_inputs``  ``image_pattern = "<image>./</image>"``
vLLM-Omni ``_get_prompt_updates``  ``image_pattern = "(<image>./</image>)"``
============================  ======================================

The HF processor's ``re.split`` target has **no** parens, so the ``(`` and
``)`` survive as ordinary text tokens either side of the expanded image span.
vLLM-Omni's ``PromptReplacement`` target **includes** them, so vLLM consumes
them.  Audio is the mirror image: vLLM's target carries parens and ModelBest's
script does not write them.

Consequence: after the contraction below, the ids vLLM re-expands can differ
from the ids the HF side produced by the two paren tokens per media item.  That
is a real open question, not a solved one -- it cannot be settled on the
authoring machine because base vLLM's ``_apply_prompt_updates`` is not
installed here.  The signal to check on the first real run is
``training/rollout_actor_probs_pearson_corr``: the text-only run measured
0.986, so a materially lower value on the omni run points here first.
"""
_IMAGE_PLACEHOLDER = "<|vision_start|><|image_pad|><|vision_end|>"
# 展开成 N 个 pad 的实现（与 token id 表、几何预算同一个模块，见 geometry.py）。
# 这是「训练序列里 image span 必须与引擎等长」的唯一执行点：文本层展开后，
# 引擎的 PromptReplacement 目标失配、走恢复路径，回传 ids 与训练 ids 逐 token
# 相等（audio 现在就是这个形态，真机已验证）。
from verl_omni_ext.models.qwen3_6_whisper.geometry import (  # noqa: E402
    _DISABLE_ENV as _EXPAND_DISABLE_ENV,
    carries_media as _carries_media_text,
    count_media_markers as _count_media_markers,
    render_expanded_image_placeholder as _render_expanded_image,
)
# Parens, deliberately, even though ModelBest's inference script writes audio
# WITHOUT them. The paren form is the only one both consumers accept: the HF
# processor's re.split target is the bare inner literal, so it finds and expands
# `<audio>./</audio>` whether or not parens surround it (they survive as two
# ordinary text tokens), whereas vLLM-Omni's PromptReplacement target is the
# paren-wrapped string and matches nothing without them. Writing the bare form
# would work in training and silently fail to place audio embeddings in rollout.
_AUDIO_PLACEHOLDER = "(<audio>./</audio>)"

_VLLM_IMAGE_PATTERN = "<|vision_start|><|image_pad|><|vision_end|>"
_VLLM_AUDIO_PATTERN = "(<audio>./</audio>)"

_CALL_SHIM_FLAG = "_verl_minicpmo_call_shim"
_DEDUP_DISABLE_ENV = "MINICPMO_DISABLE_MM_DEDUP"

# Whisper's only defined rate; the launch script also passes it as
# ``++data.mm_processor_kwargs.sampling_rate``. Mirrors
# ``minicpmo_5_0_dataset._DEFAULT_SAMPLING_RATE`` -- duplicated rather than
# imported because that module imports ``verl.utils.dataset.rl_dataset``, and
# the processor is built before the dataset on the rollout replica.
_DEFAULT_SAMPLING_RATE = 16000


def _bless_processor_for_verl(processor):
    """Give the processor a ``__call__`` that speaks verl's keyword vocabulary."""
    cls = type(processor)
    if getattr(cls, _CALL_SHIM_FLAG, False):
        return processor
    orig_convert = getattr(cls, "_convert_omni_to_inputs")

    _PARALLEL_FIELDS = (
        "grids",
        "source_image_visual_tokens",
        "patch_visual_tokens",
    )

    def _read_field(images, field):
        """从属性 / dict / data 三种存储里读，返回 (值, 来源)。"""
        try:
            if hasattr(images, field):
                v = getattr(images, field)
                if v is not None:
                    return v, "attr"
        except Exception:
            pass
        try:
            if field in images:
                return images[field], "dict"
        except Exception:
            pass
        try:
            if hasattr(images, "data") and isinstance(images.data, dict):
                if field in images.data:
                    return images.data[field], "data"
        except Exception:
            pass
        return None, "absent"

    def _write_field(images, field, value):
        """三路写回，确保 orig_convert 无论读哪个存储都能拿到新值。"""
        results = {}
        try:
            setattr(images, field, value)
            results["attr"] = "OK"
        except Exception as e:
            results["attr"] = f"FAIL: {e}"
        try:
            images[field] = value
            results["dict"] = "OK"
        except Exception as e:
            results["dict"] = f"FAIL: {e}"
        try:
            if hasattr(images, "data") and isinstance(images.data, dict):
                images.data[field] = value
                results["data"] = "OK"
            else:
                results["data"] = "SKIP"
        except Exception as e:
            results["data"] = f"FAIL: {e}"
        return results

    def _to_size_tuple(size):
        """把 tensor([224, 224]) / [224, 224] / (224, 224) 统一成 (224, 224)。"""
        if hasattr(size, "tolist"):
            size = size.tolist()
        if isinstance(size, (list, tuple)) and len(size) == 2:
            return (int(size[0]), int(size[1]))
        return None

    def safe_convert_omni_to_inputs(self, images, *args, **kwargs):
        # ---- 读取 image_sizes（三种存储都试）----
        image_sizes, src = _read_field(images, "image_sizes")

        batch_size = len(image_sizes) if image_sizes is not None else 1

        # ---- 防御 audio_phs[index] 越界（修复 processing_minicpmo line 1682 崩溃）----
        audio_phs, audio_src = _read_field(images, "audio_phs")
        if audio_phs is None or not isinstance(audio_phs, (list, tuple)):
            _write_field(images, "audio_phs", [[] for _ in range(batch_size)])
        elif len(audio_phs) < batch_size:
            audio_phs = list(audio_phs) + [[] for _ in range(batch_size - len(audio_phs))]
            _write_field(images, "audio_phs", audio_phs)

        if image_sizes is None:
            return orig_convert(self, images, *args, **kwargs)

        # ---- 逐字段修补视觉相关元数据 ----
        for field in _PARALLEL_FIELDS:
            old, old_src = _read_field(images, field)
            new_val = []
            for idx, sizes in enumerate(image_sizes):
                expected_len = len(sizes)
                cur = []

                if field == "grids":
                    for s in sizes:
                        t = _to_size_tuple(s)
                        cur.append(t)
                else:
                    if old is not None:
                        try:
                            if idx < len(old):
                                g = old[idx]
                                if isinstance(g, (list, tuple)):
                                    cur = list(g)
                                else:
                                    cur = [g]
                        except Exception:
                            cur = []
                    if len(cur) < expected_len:
                        cur.extend([None] * (expected_len - len(cur)))
                    elif len(cur) > expected_len:
                        cur = cur[:expected_len]

                new_val.append(cur)

            _write_field(images, field, new_val)

        return orig_convert(self, images, *args, **kwargs)

    def __call__(self, *args, **kwargs):
        tok = getattr(self, "tokenizer", None)
        if tok is not None:
            # ---------------- 1. 注入字符串类型的模态边界 Token ----------------
            # processing_minicpmo.py 的 get_audio_placeholder 用 self.tokenizer.audio_start
            # 构造 audio placeholder 字符串，然后 tokenize。
            # 必须用真实的特殊 token 字符串，不能用 <audio>（=unk_token_id）。
            if not hasattr(tok, "audio_start"):
                tok.audio_start = "<|audio_start|>"
            if not hasattr(tok, "audio_end"):
                tok.audio_end = "<|audio_end|>"

            if not hasattr(tok, "im_start"):
                tok.im_start = "<|vision_start|>"
            if not hasattr(tok, "im_end"):
                tok.im_end = "<|vision_end|>"

            if not hasattr(tok, "slice_start"):
                tok.slice_start = "<|image_pad|>"
            if not hasattr(tok, "slice_end"):
                tok.slice_end = "<|image_pad|>"

            if not hasattr(tok, "spk_start"):
                tok.spk_start = "<|audio_start|>"
            if not hasattr(tok, "spk_end"):
                tok.spk_end = "<|audio_end|>"

            # ---------------- 2. 注入数字 ID 类型的模态边界属性 ----------------
            if not hasattr(tok, "im_start_id"):
                for name in ["<|vision_start|>", "<image>", "<im_start>"]:
                    try:
                        tid = tok.convert_tokens_to_ids(name)
                        if tid is not None and tid != getattr(tok, "unk_token_id", None):
                            tok.im_start_id = tid
                            break
                    except Exception:
                        pass
                if not hasattr(tok, "im_start_id"):
                    tok.im_start_id = -1

            if not hasattr(tok, "im_end_id"):
                for name in ["<|vision_end|>", "</image>", "<im_end>"]:
                    try:
                        tid = tok.convert_tokens_to_ids(name)
                        if tid is not None and tid != getattr(tok, "unk_token_id", None):
                            tok.im_end_id = tid
                            break
                    except Exception:
                        pass
                if not hasattr(tok, "im_end_id"):
                    tok.im_end_id = -1

            if not hasattr(tok, "slice_start_id"):
                for name in ["<|vision_pad|>", "<slice>"]:
                    try:
                        tid = tok.convert_tokens_to_ids(name)
                        if tid is not None and tid != getattr(tok, "unk_token_id", None):
                            tok.slice_start_id = tid
                            break
                    except Exception:
                        pass
                if not hasattr(tok, "slice_start_id"):
                    tok.slice_start_id = -1

            if not hasattr(tok, "slice_end_id"):
                for name in ["<|vision_pad|>", "</slice>"]:
                    try:
                        tid = tok.convert_tokens_to_ids(name)
                        if tid is not None and tid != getattr(tok, "unk_token_id", None):
                            tok.slice_end_id = tid
                            break
                    except Exception:
                        pass
                if not hasattr(tok, "slice_end_id"):
                    tok.slice_end_id = -1

            # 音频与说话人数字 ID 兜底
            for prefix in ("audio", "spk"):
                for suffix in ("start_id", "end_id"):
                    attr = f"{prefix}_{suffix}"
                    if not hasattr(tok, attr):
                        str_attr = f"{prefix}_{suffix.split('_')[0]}"
                        target_str = getattr(tok, str_attr, None)
                        tid = None
                        if target_str:
                            try:
                                tid = tok.convert_tokens_to_ids(target_str)
                            except Exception:
                                pass
                        if tid is None or tid == getattr(tok, "unk_token_id", None):
                            tid = tok.im_end_id
                        setattr(tok, attr, tid)

        # -------------------- 模态参数清洗 --------------------
        videos = kwargs.pop("videos", None)
        kwargs.pop("video_metadata", None)
        kwargs.pop("do_sample_frames", None)
        if videos:
            raise NotImplementedError(
                "MiniCPMOProcessor cannot take video: its __call__ signature is "
                "(text, images, audios, audio_parts, ...) with no `videos` parameter. This is not "
                "a gap -- vLLM-Omni's own process_videos routes frames through the image path at "
                "max_slice_nums=1, so on this model video *is* N images. The supported path is "
                "MiniCPMOOmniRLHFDataset._process_multi_modal_info, which samples frames into "
                "`images` and returns videos=None; reaching here means something upstream put "
                "frames in `videos` instead. See MiniCPMOOmniRLHFDataset._process_multi_modal_info."
            )

        # 统一 audio 命名 -> audios
        if "audio" in kwargs:
            kwargs["audios"] = kwargs.pop("audio")

        raw_images = kwargs.get("images", None)
        images_in_args = False
        raw_text = kwargs.get("text", None)

        if raw_images is None and len(args) > 1:
            raw_images = args[1]
            images_in_args = True

        if raw_text is None and len(args) > 0:
            raw_text = args[0]

        # -------------------- 图像维度规整 (batch x items) --------------------
        if raw_images is not None:
            if hasattr(raw_images, "size") and hasattr(raw_images, "convert"):
                adapted_images = [[raw_images]]
            elif isinstance(raw_images, (list, tuple)) and len(raw_images) > 0:
                if not isinstance(raw_images[0], (list, tuple)):
                    if isinstance(raw_text, str) or (
                        isinstance(raw_text, (list, tuple)) and len(raw_text) == 1
                    ):
                        adapted_images = [list(raw_images)]
                    else:
                        adapted_images = raw_images
                else:
                    adapted_images = raw_images
            else:
                adapted_images = raw_images

            if images_in_args:
                args = (args[0], adapted_images) + args[2:]
            else:
                kwargs["images"] = adapted_images

        # -------------------- 音频维度规整 (batch x items) --------------------
        raw_audios = kwargs.get("audios", None)
        if raw_audios is not None:
            if not isinstance(raw_audios, (list, tuple)):
                kwargs["audios"] = [[raw_audios]]
            elif len(raw_audios) > 0 and not isinstance(raw_audios[0], (list, tuple)):
                if isinstance(raw_text, str) or (
                    isinstance(raw_text, (list, tuple)) and len(raw_text) == 1
                ):
                    kwargs["audios"] = [list(raw_audios)]
                else:
                    kwargs["audios"] = [[a] for a in raw_audios]

        return super(shim, self).__call__(*args, **kwargs)

    shim = type(
        f"{cls.__name__}VerlShim",
        (cls,),
        {
            "__call__": __call__,
            "_convert_omni_to_inputs": safe_convert_omni_to_inputs,
            _CALL_SHIM_FLAG: True,
        },
    )
    processor.__class__ = shim
    return processor


_WARNED_ONCE = set()

# ``VideoSpec`` -> 每帧的展开占位符列表（不含音频占位符，那一个不在缓存里，
# 因为 ``use_audio_in_video`` / ``sampling_rate`` 与帧无关）。之所以缓存**文本**
# 而不是帧：帧只在这一步用一次尺寸，缓存 32 张 PIL 是几十 MB，缓存字符串是几 KB。
# 上限保守（清空而非 LRU，命中率不是这里的重点，避免无界增长才是）。
_VIDEO_PARTS_CACHE = {}
_VIDEO_PARTS_CACHE_MAX = 256


def _warn_once(key, message):
    """每个进程只打一次同类警告。

    这个函数在 ``doc2len`` 的路径上，会对每一行数据调用；不设闸会让日志被
    同一个问题刷满，设了闸又怕看不见 —— 所以打在 stdout（和 ``[rollout-patch]``
    同一路），一行带完整原因。
    """
    if key in _WARNED_ONCE:
        return
    _WARNED_ONCE.add(key)
    print(f"[qwen36-whisper] {message}", flush=True)


def _load_image_for_expansion(item):
    """取出一张图，复用数据集那份 ``_load_image``。

    不复刻解码逻辑：``{"type": "image"}`` 的载荷有 PIL / bytes / 路径三种形态，
    数据集已经有一份把三者归一成 RGB PIL 的实现（``minicpmo_5_0/dataset.py``），
    两份实现迟早在 EXIF / 调色板这些边角上分叉，而分叉的后果是两侧 pixel_values
    不是同一张图。

    延迟 import：那个模块拉 ``verl.utils.dataset.rl_dataset``，而 processor 在
    rollout replica 上先于 dataset 构建（见 ``_DEFAULT_SAMPLING_RATE`` 的注释）。
    调用时（agent loop / doc2len）dataset 一定已经 import 过了。
    """
    from verl_omni_ext.models.minicpmo_5_0.dataset import _load_image

    return _load_image(item)


def _image_placeholder_for_item(item):
    """一个 ``{"type": "image"}`` item -> 展开后的占位符串（见 ``_flatten_messages``）。

    失败时退回**未展开**的三连串并打警告，而不是抛错：本函数在 ``doc2len``
    路径上（``rl_dataset.py:214`` → ``processor.apply_chat_template``），那里抛
    异常等于样本被静默丢掉 —— 本仓库最贵的失败形态。退回三连串的样本还有两层
    保险：训练侧的兜底网（``mm_inputs._expand_output_prompt_ids``，命中时会打
    警告，把长度补齐成 N 个 pad），以及 ``_process_multi_modal_info`` 会用同一个
    ``_load_image`` 对同一个 item 再解一次 —— 真正的数据错误在那里响亮地抛。
    """
    try:
        return _render_expanded_image(_load_image_for_expansion(item))
    except Exception as e:  # noqa: BLE001
        _warn_once(
            f"expand-image:{type(e).__name__}",
            f"WARNING: could not size one image span ({type(e).__name__}: {e}); that <image> "
            "keeps the compact placeholder for now and the trainer-side net "
            "(mm_inputs._expand_output_prompt_ids) has to fix its length later. See "
            "qwen3_6_whisper/geometry.py.",
        )
        return _IMAGE_PLACEHOLDER


def _expand_text_images(text):
    """文本片段里的 ``<image>`` 字面量 -> 紧凑三连串，并警告一次。

    这里**没法**展开成 N 个 pad：一个字符串片段旁边没有可枚举的图片对象，
    尺寸也就无从谈起。真实数据不会走到这里 —— ``RLHFDataset._build_messages``
    会把 ``<image>`` 切成独立的 ``{"type": "image"}`` item（那一条路径由
    ``_image_placeholder_for_item`` 展开）。所以命中即说明 prompt 的组装方式和
    预期不一样，值得一行警告：这种样本的长度对齐要靠训练侧的兜底网
    （``mm_inputs._expand_output_prompt_ids``）。``doc2len`` 对纯文本 prompt
    的调用也会命中，且本来就没有图，所以只警告不抛错。
    """
    if "<image>" not in text:
        return text
    _warn_once(
        "compact-image-in-text",
        "WARNING: a plain-string content part carries a literal '<image>'; it cannot be "
        "sized here, so it stays a compact placeholder until the trainer-side net expands it. "
        "If the engine already expanded it natively, see geometry._DROP_SENTINELS_ENV.",
    )
    return text.replace("<image>", _IMAGE_PLACEHOLDER)


def _flatten_messages(messages):
    """Render structured media content with the checkpoint template spacing.

    Concatenate parts without adding newlines. Image spans are pre-expanded to
    the native final tokens; audio keeps the Processor-recognized compact
    placeholder. URL item types are normalized without stringifying dictionaries.
    Video currently uses the shared deterministic frames-as-images pipeline.
    Return new messages because media decoding consumes the same input messages."""
    flattened = []
    for message in messages:
        content = message.get("content")
        if isinstance(content, str):
            new_content = _expand_text_images(content)
            if "<audio>" in new_content and not new_content.startswith("(<audio>"):
                new_content = new_content.replace("<audio>", _AUDIO_PLACEHOLDER)
            flattened.append({**message, "content": new_content})
            continue

        if not isinstance(content, list):
            flattened.append(message)
            continue

        parts = []
        for item in content:
            if not isinstance(item, dict):
                parts.append(_expand_text_images(str(item)))
                continue
            kind = item.get("type")
            if kind == "text":
                parts.append(_expand_text_images(item.get("text", "")))
            elif kind in ("image", "image_url") or "image" in item or "image_url" in item:
                payload = item
                if "image_url" in item and "image" not in item:
                    url = item["image_url"]
                    payload = {**item, "image": url.get("url") if isinstance(url, dict) else url}
                parts.append(_image_placeholder_for_item(payload))
            elif kind in ("audio", "audio_url") or "audio" in item or "audio_url" in item:
                parts.append(_AUDIO_PLACEHOLDER)
            elif kind in ("video", "video_url") or "video" in item or "video_url" in item:
                payload = item
                if "video_url" in item and "video" not in item:
                    url = item["video_url"]
                    payload = {**item, "video": url.get("url") if isinstance(url, dict) else url}
                parts.append(_video_placeholders(payload))
            else:
                parts.append(str(item))
        flattened.append({**message, "content": "".join(parts)})
    return flattened


def _video_placeholders(item):
    """Render one ``<video>`` item as its frame (and optional audio) placeholders.

    Frames are joined with newlines rather than concatenated, matching how
    ModelBest's own script separates consecutive media in a message.  The
    separator is ordinary text on both sides -- the HF processor's ``re.split``
    target is the inner literal and vLLM-Omni's ``PromptReplacement`` target is
    the paren-wrapped literal, and neither includes surrounding whitespace -- so
    it changes the token count by one per frame boundary and nothing else.

    Each frame gets an **expanded** placeholder (``_image_placeholder_for_item``'s
    sibling for a frame that has no item dict), for the same reason images do:
    the engine expands each frame's placeholder to that frame's own N, so the
    trainer has to send it already expanded or the two sequences differ by N-1
    per frame.  Frames are per-frame sized, not per-clip: ``_bound_pixels``
    only shrinks frames above 448², and the processor's ``smart_resize`` then
    rounds each frame to its own grid, which for a non-uniform clip need not be
    the same N twice.

    That costs one decode here.  The rendered text is cached per ``VideoSpec``
    (frozen/hashable, the module's own cache key) together with the two env
    switches that shape it, so the decode happens once per clip per process
    instead of once per ``apply_chat_template`` call -- ``doc2len`` and the
    agent loop both call through here.

    The audio placeholder is emitted only when the clip actually yielded a
    waveform.  ``extract_video_audio`` returns None for a silent or
    undecodable track and the dataset drops the entry, so asking it here (the
    decode is cached) is what keeps the placeholder count and the media count
    equal for a partly-silent corpus.
    """
    from verl_omni_ext.models.qwen3_6_whisper.minicpmo_5_0_video import (
        extract_video_audio,
        use_audio_in_video,
        video_spec_from_item,
    )

    spec = video_spec_from_item(item)
    key = (
        spec,
        os.environ.get(_EXPAND_DISABLE_ENV, "0"),
        os.environ.get("MINICPMO_IMAGE_SPAN_DROP_SENTINELS", "1"),
    )
    cached = _VIDEO_PARTS_CACHE.get(key)
    if cached is None:
        from verl_omni_ext.models.qwen3_6_whisper.minicpmo_5_0_video import (
            count_frames,
            sample_frames,
        )

        try:
            parts = [_render_expanded_image(frame) for frame in sample_frames(spec)]
        except Exception as e:  # noqa: BLE001
            # 解码失败：退回修复前的紧凑形态（长度已由 mm_inputs 的兜底网负责）。
            # 这里不吞「视频读不了」这件事本身：count_frames 走同一个 _probe，
            # 大概率同样抛出来，那才是应该响的地方。
            _warn_once(
                f"expand-video:{type(e).__name__}",
                f"WARNING: could not decode a video's frames to size their spans "
                f"({type(e).__name__}: {e}); falling back to compact placeholders for this clip.",
            )
            parts = [_IMAGE_PLACEHOLDER] * count_frames(spec)
        if len(_VIDEO_PARTS_CACHE) >= _VIDEO_PARTS_CACHE_MAX:
            _VIDEO_PARTS_CACHE.clear()
        _VIDEO_PARTS_CACHE[key] = parts
        cached = parts

    parts = list(cached)
    if use_audio_in_video():
        sampling_rate = int(item.get("sampling_rate") or _DEFAULT_SAMPLING_RATE)
        if extract_video_audio(spec, sampling_rate) is not None:
            parts.append(_AUDIO_PLACEHOLDER)
    return "\n".join(parts)


def _bind_chat_template(processor):
    """Route ``processor.apply_chat_template`` through the tokenizer, after flattening.

    Two independent reasons this cannot be the inherited implementation:

    * ``ProcessorMixin.apply_chat_template`` renders whatever content it is
      given, and this checkpoint's template does not understand verl's
      structured lists -- it expects the flat string form.
    * ModelBest's own script calls ``processor.tokenizer.apply_chat_template``,
      not ``processor.apply_chat_template``.  The tokenizer is where the
      template lives on this checkpoint (``chat_template.jinja`` is present,
      ``chat_template.json`` is absent -- see ``_ensure_chat_template``).

    Plain-string content passes through untouched, so ``doc2len``'s length
    measurement and ``_rejects_doc2len``'s smoke test behave exactly as before.
    """
    import types

    def apply_chat_template(self, messages, **kwargs):
        flat = _flatten_messages(messages)
        rendered = self.tokenizer.apply_chat_template(flat, **kwargs)
        # 把渲染结果也递给 diag：**只有渲染出来的文本里的 pad 数才是真凭据**
        # （``tokenize=False`` 时 rendered 就是最终 prompt 字符串）。
        _template_diag_once(messages, flat, rendered, kwargs)
        return rendered

    processor.apply_chat_template = types.MethodType(apply_chat_template, processor)
    return processor


# 一次性物证（每进程一条）：这条 shim 到底有没有被调用、被喂进来的 messages 是什么
# 形态、**渲染出来的 prompt 文本里有几个 pad**。**「装了却不知道有没有跑到」是本仓库
# 最贵的失效形态**（见 CLAUDE.md「L2 的敌人是静默失效」）——尤其是这一条：如果图像
# 在文本层没有展开成 N 个 pad，训练序列就只有 1 个 pad，而引擎按自己的几何展开成 N 个，
# 两侧长度差 N-1，结果就是 `_assert_bounds_agree` 的 bound mismatch 或者 GSPO ratio
# 变噪声。一条 diag 就能把这三种形态（shim 没跑到 / 紧凑三连串 / 展开成功）分开。
#
# 2026-10-10 21:5x 修过一次，原因是它**等于没装**：原来取「本进程的第一次调用」，
# 而每个进程的第一次调用其实是 ``doc2len`` 的冒烟测试 —— 那是一段 4 个字符的纯文本，
# 既没有图也没有音（真机日志里 25 个进程打印的全是同一句
# ``shapes=['str(len=4,<image>=0)'] pads_in_flat_text=0``）。真正想问的问题（图像到
# 底展开了没有）一次都没被回答，却占满了 grep 结果。现在改成「第一次**带媒体**的
# 调用」，并把渲染结果里的 pad 数、以及此刻展开开关的取值一起打出来 —— 后者是判断
# 泄漏（raylet 里还留着 MINICPMO_DISABLE_IMAGE_EXPAND=1）还是代码路径问题的唯一凭据。
_TEMPLATE_DIAG = []
# 「这次调用带媒体吗」的判据取**扁平化之后的文本**，不取 messages 形态：doc2len 的
# 冒烟测试也是一段 str，形态分不开这两者，文本里的占位符才分得开。判据本身在
# geometry（纯 stdlib）里，测试在 tests/qwen3_6_whisper/test_diagnostics.py。


def _shape_of_content(content):
    """把一段 content 描述成可 grep 的短标签（不打印正文，避免刷屏）。"""
    if isinstance(content, str):
        return f"str(len={len(content)},<image>={content.count('<image>')})"
    if isinstance(content, list):
        kinds = []
        for item in content:
            if not isinstance(item, dict):
                kinds.append(type(item).__name__)
                continue
            payload = item.get("image", item.get("audio", item.get("video")))
            kinds.append(f"{item.get('type')}:{type(payload).__name__}")
        return "list[" + ",".join(kinds) + "]"
    return type(content).__name__


def _media_counts(text):
    """一段文本里的媒体占位符计数。``n/a`` = 这次调用没渲染成文本（tokenize=True）。"""
    counts = _count_media_markers(text)
    if counts is None:
        return "n/a"
    return " ".join(f"{k}={v}" for k, v in counts.items())


def _template_diag_once(messages, flat, rendered, kwargs):
    if _TEMPLATE_DIAG:
        return
    flat_text = "\n".join(m.get("content") for m in flat if isinstance(m.get("content"), str))
    if not _carries_media_text(flat_text):
        return  # 纯文本调用（doc2len 冒烟测试就在这一类），不占这条一次性物证
    _TEMPLATE_DIAG.append(1)
    shapes = [_shape_of_content(m.get("content")) for m in messages if isinstance(m, dict)]
    print(
        f"[qwen36-whisper] template-diag (first media call in pid={os.getpid()}): "
        f"tokenize={kwargs.get('tokenize')} msgs={len(messages)} shapes={shapes} "
        f"flat[{_media_counts(flat_text)}] rendered[{_media_counts(rendered)}] "
        f"expand_disable_env={os.environ.get(_EXPAND_DISABLE_ENV, '<unset>')!r} "
        f"→ rendered.image_pad>1 就是文本层展开生效；==1 且 flat.image_pad>=1 就是紧凑形态"
        f"（这一路训练序列只有 1 个 pad，对齐只能靠引擎原生展开或训练侧兜底展开；"
        f"expand_disable_env=='1' 时先查 worker_env 的撤销有没有跑）",
        flush=True,
    )


def _bind_dedup_pad_tokens(processor):
    """Contract expanded media spans back to their placeholder literals.

    **Whisper 现在不再用这条桥**（除非显式打开）——见下面的 "Now obsolete" 一节。

    The mismatch this bridges
    ------------------------
    ``AgentLoopWorker.apply_chat_template`` takes ``prompt_ids`` from the *HF
    processor*, so they are **already expanded**: each media item has become
    ``im_start unk*N im_end`` (plus slice structure for UHD images) or
    ``audio_start unk*N audio_end``.  Training needs exactly that -- ``image_bound``
    indexes into those ids.

    Rollout needs the opposite.  ``_preprocess_input`` hands vLLM
    ``{"prompt_token_ids": prompt_ids}``, and vLLM-Omni's ``_get_prompt_updates``
    installs ``PromptReplacement`` objects whose *target* is the placeholder
    literal ``(<image>./</image>)`` / ``(<audio>./</audio>)``.  Against
    already-expanded ids that target matches nothing, so no media embedding gets
    placed.

    So the contraction is not an optimisation -- it is what makes the rollout
    prompt and the training prompt describe the same thing.  ``verl-omni`` calls
    it at ``vllm_omni_async_server.py:539`` for exactly this purpose.

    Why this differs from the Qwen implementation
    ---------------------------------------------
    ``Qwen3OmniThinkerAdapter``'s version collapses *runs of one repeated pad
    token*, because Qwen's replacement target is a single ``<|image_pad|>``.
    MiniCPM-o's target is a multi-token text pattern, and its expanded span is
    heterogeneous (start/end sentinels, unk runs, per-slice sentinels).  So this
    rewrites whole spans into the pattern's token ids rather than thinning a run.

    What is NOT verified
    --------------------
    Base vLLM's ``_apply_prompt_updates`` is not installed on the authoring
    machine, so the claim "vLLM re-expands this to exactly the length the HF
    processor produced" is reasoned, not measured.  Hence: a loud one-time report
    of what was contracted, and ``MINICPMO_DISABLE_MM_DEDUP=1`` to turn the whole
    thing off.  If rollout logprobs and training logprobs disagree on the omni
    run -- watch ``training/rollout_actor_probs_pearson_corr``, which the
    text-only run measured at 0.986 -- this function is the first suspect.

    Now obsolete for whisper (and actively harmful)
    -----------------------------------------------
    The premise above -- "vLLM needs the placeholder literal, training needs the
    expansion" -- was what forced the two sides apart: the engine then owned the
    expansion, and the trainer could only copy its *shape* by guessing.  Since
    the text-layer expansion (`_flatten_messages` →
    ``geometry.render_expanded_image_placeholder``) both sides send and receive
    the same ids, and the engine's ``PromptReplacement`` target is deliberately
    left unmatched so that the ext's recovery path builds the placeholder
    ranges instead.

    Contracting here would undo exactly that: the literal would match again, the
    engine would expand it its own way, and the returned ids would once more
    depend on whether the engine eats the sentinels.  So the contraction is
    skipped (with a warning) while the text-layer expansion is on -- the only
    case where enabling both could look reasonable is precisely the case where
    ``MINICPMO_DISABLE_IMAGE_EXPAND=1`` has reverted to the old design.
    """
    import types

    reported = []

    def dedup_pad_tokens(self, prompt_ids):
        if os.environ.get(_DEDUP_DISABLE_ENV, "0") == "1":
            return prompt_ids

        if os.environ.get(_EXPAND_DISABLE_ENV, "0") != "1":
            if "obsolete" not in reported:
                reported.append("obsolete")
                print(
                    f"[qwen36-whisper] dedup_pad_tokens is now a no-op: the **image** spans "
                    "(and video frames, which are images) are expanded on purpose (text-layer "
                    "expansion in _flatten_messages, see geometry.py), and contracting them "
                    "would hand the expansion back to the engine. Audio is NOT expanded here "
                    "-- it keeps the compact '(<audio>./</audio>)' so the engine's own "
                    "PromptReplacement matches and expands it. Set MINICPMO_DISABLE_IMAGE_EXPAND=1 "
                    "to restore the old design, or "
                    f"{_DEDUP_DISABLE_ENV}=1 to silence this.",
                    flush=True,
                )
            return prompt_ids

        tokenizer = getattr(self, "tokenizer", None)
        if tokenizer is None:
            return prompt_ids

        spec = _media_span_spec(tokenizer)
        if spec is None:
            return prompt_ids

        contracted, counts = _contract_media_spans(list(prompt_ids), spec)

        if not reported:
            reported.append(True)
            # print, not logger: logger.info from a Ray worker does not reach the
            # driver's captured output on this stack (proven twice).
            print(
                "[verl-omni] MiniCPM-o rollout prompt contraction, first call: "
                f"{len(prompt_ids)} -> {len(contracted)} ids; "
                f"image spans={counts['image']} audio spans={counts['audio']}. "
                "vLLM-Omni re-expands these placeholder literals itself; training keeps the "
                f"expanded ids. Set {_DEDUP_DISABLE_ENV}=1 to disable.",
                flush=True,
            )

        return contracted

    processor.dedup_pad_tokens = types.MethodType(dedup_pad_tokens, processor)
    return processor


def _media_span_spec(tokenizer):
    """Collect the token ids that delimit MiniCPM-o's expanded media spans.

    Returns None when the tokenizer does not expose them, which is the signal to
    leave the prompt alone rather than guess.  All six sentinel ids are set by
    the checkpoint's own tokenizer (``im_start_id`` / ``slice_start_id`` /
    ``audio_start_id`` and their ``_end_`` counterparts) and read the same way by
    ``MiniCPMOProcessor._convert``.
    """
    names = (
        "im_start_id",
        "im_end_id",
        "slice_start_id",
        "slice_end_id",
        "audio_start_id",
        "audio_end_id",
    )
    ids = {}
    for name in names:
        value = getattr(tokenizer, name, None)
        if value is None:
            logger.warning(
                "MiniCPM-o prompt contraction disabled: tokenizer has no %s, so the expanded "
                "media spans cannot be located. Rollout will receive already-expanded prompt ids "
                "and vLLM-Omni's placeholder replacement will match nothing.",
                name,
            )
            return None
        ids[name] = int(value)

    def encode(pattern):
        return list(tokenizer.encode(pattern, add_special_tokens=False))

    try:
        image_pattern_ids = encode(_VLLM_IMAGE_PATTERN)
        audio_pattern_ids = encode(_VLLM_AUDIO_PATTERN)
    except Exception as e:
        logger.warning("MiniCPM-o prompt contraction disabled: could not encode placeholders: %r", e)
        return None

    return {
        **ids,
        "image_pattern_ids": image_pattern_ids,
        "audio_pattern_ids": audio_pattern_ids,
    }


def _contract_media_spans(ids, spec):
    """Replace each expanded media span with its placeholder literal's token ids.

    An image span runs from an ``im_start`` to the last ``im_end`` / ``slice_end``
    that still belongs to the same image.  UHD images expand to a *group* --
    a global view followed by slice rows, with ordinary text tokens (newlines)
    between them -- and the whole group corresponds to one
    ``(<image>./</image>)`` in the source text, so the group is contracted as a
    unit.  A span is only continued across a gap if the very next sentinel is a
    ``slice_start``; anything else closes it.

    Audio spans are simple: ``audio_start`` .. ``audio_end``, no slicing.
    """
    image_starts = {spec["im_start_id"], spec["slice_start_id"]}
    image_ends = {spec["im_end_id"], spec["slice_end_id"]}
    audio_start, audio_end = spec["audio_start_id"], spec["audio_end_id"]

    out, counts = [], {"image": 0, "audio": 0}
    i, n = 0, len(ids)

    while i < n:
        token = ids[i]

        if token in image_starts:
            j = _scan_image_group(ids, i, image_starts, image_ends, spec["slice_start_id"])
            if j is not None:
                out.extend(spec["image_pattern_ids"])
                counts["image"] += 1
                i = j
                continue

        if token == audio_start:
            j = _scan_to(ids, i, audio_end)
            if j is not None:
                out.extend(spec["audio_pattern_ids"])
                counts["audio"] += 1
                i = j
                continue

        out.append(token)
        i += 1

    return out, counts


def _scan_image_group(ids, start, image_starts, image_ends, slice_start_id):
    """Index just past a full image group, or None if it never closes.

    Returning None on an unterminated span is deliberate: the token is then
    emitted verbatim and the prompt is left as it was.  A truncated prompt
    (``max_prompt_length`` cutting through an image) is the realistic way to get
    here, and passing it through unchanged is safer than contracting half a span.
    """
    n = len(ids)
    i, end = start, None

    while i < n:
        if ids[i] in image_ends:
            end = i + 1
            # A slice row may follow, separated by newline text tokens. Look
            # ahead for the next sentinel; only slice_start continues this group.
            k = end
            while k < n and ids[k] not in image_starts and ids[k] not in image_ends:
                k += 1
            if k < n and ids[k] == slice_start_id:
                i = k
                continue
            return end
        i += 1

    return end


def _scan_to(ids, start, end_id):
    """Index just past ``end_id``, or None if it does not occur after ``start``."""
    for i in range(start + 1, len(ids)):
        if ids[i] == end_id:
            return i + 1
    return None


def build_minicpmo_processor(model_path: str, trust_remote_code: bool = True):
    """Construct MiniCPM-o's remote-code processor directly.

    Use only as a fallback after ``hf_processor`` has returned None.

    Args:
        model_path: Local checkpoint directory.
        trust_remote_code: Must be True for this checkpoint; threaded from the
            trainer config rather than hardcoded so a future natively-supported
            MiniCPM-o still works.

    Returns:
        The processor, or None if this checkpoint is not MiniCPM-o, the
        remote-code import failed, or no chat template could be found for it.
        Returning None (rather than raising) keeps the caller's existing "warn
        and carry on" behaviour intact -- text-only training does not need a
        processor at all.
    """
    try:
        from transformers import AutoConfig, AutoProcessor, PreTrainedTokenizerBase
    except ImportError:  # pragma: no cover - transformers is always present in training
        return None

    try:
        # No use_fast=True: this is remote code with no fast/slow variants, and
        # an unexpected kwarg into remote code is a TypeError for no benefit.
        processor = AutoProcessor.from_pretrained(model_path, trust_remote_code=trust_remote_code)
    except Exception as e:
        logger.warning(
            "Could not build MiniCPM-o processor from %s: %s: %s. If this is an "
            "AttributeError from AutoImageProcessor.register, the register guard did not run -- "
            "make sure verl_omni was imported (VERL_USE_EXTERNAL_MODULES=verl_omni).",
            model_path,
            type(e).__name__,
            e,
        )
        return None

    if isinstance(processor, PreTrainedTokenizerBase):
        # Newer transformers can legitimately fall back to a tokenizer backend.
        # That is "no multimodal processor", same as hf_processor's own check.
        return None

    actual = processor.__class__.__name__
    if actual != _EXPECTED_PROCESSOR_CLASS:
        logger.warning(
            "Expected %s for MiniCPM-o but AutoProcessor produced %s. Not using it: this "
            "fallback exists specifically to cover hf_processor's unsupported-class path, and "
            "an unexpected class means the assumption behind it no longer holds.",
            _EXPECTED_PROCESSOR_CLASS,
            actual,
        )
        return None

    # hf_processor attaches the config for every class it supports; several verl
    # call sites read processor.config, so keep parity.
    try:
        processor.config = AutoConfig.from_pretrained(model_path, trust_remote_code=trust_remote_code)
    except Exception as e:
        logger.warning("Could not attach config to the MiniCPM-o processor: %s: %s", type(e).__name__, e)

    template_source = _ensure_chat_template(processor, model_path, trust_remote_code)

    # Order matters: _rejects_doc2len calls processor.apply_chat_template, so the
    # rebind has to be in place before the smoke test, or the test would verify
    # an implementation that never runs in production.
    #
    # All three shims are installed unconditionally, including for text-only
    # runs. They are inert there -- flattening leaves plain-string content
    # untouched, the __call__ shim only renames kwargs that a text-only call does
    # not send, and dedup_pad_tokens is reached only when multi_modal_data is
    # non-empty (vllm_omni_async_server.py:539). Installing them always is what
    # keeps the text-only path and the omni path the same code path, so a
    # regression in one shows up in both rather than hiding until V5.
    _bless_processor_for_verl(processor)
    _bind_chat_template(processor)
    _bind_dedup_pad_tokens(processor)

    # Do not trust `template_source`: verify by rendering. See _rejects_doc2len.
    rejection = _rejects_doc2len(processor)
    if rejection:
        # Deliberately give back None rather than a processor that cannot render
        # a prompt. With None, RLHFDataset takes its tokenizer branch and
        # text-only training works; with a broken processor, doc2len throws on
        # every row, the exception is swallowed, and the dataset silently comes
        # back empty. A loud assert later beats a silent zero now.
        logger.warning(
            "Built %s from %s (chat_template source=%s) but it cannot do what doc2len does: %s. "
            "Returning None instead -- otherwise RLHFDataset would swallow that on every row "
            "(rl_dataset.py:241) and report `filter dataset len: 0` with nothing naming the "
            "cause. Text-only training still works via the tokenizer branch; multimodal will "
            "fail loudly on `assert self.processor is not None`. This is exactly what V3 run 2 "
            "and run 3 died of; run V0-10 section (5) to see it in seconds instead of 16 cards. "
            "Running from %s -- if that is not the tree you edited, you are hitting pitfall 22.",
            _EXPECTED_PROCESSOR_CLASS,
            model_path,
            template_source,
            rejection,
            _provenance(),
        )
        return None

    logger.info(
        "Built MiniCPM-o processor (%s) directly and verified it renders: verl's hf_processor "
        "rejects this class (`case _: raise ValueError` in verl/utils/tokenizer/tokenizer.py) "
        "and returns None. chat_template source=%s; the Qwen3.6 adapter binds grid "
        "M-RoPE after constructing this processor. Running from %s.",
        actual,
        template_source,
        _provenance(),
    )
    return processor
