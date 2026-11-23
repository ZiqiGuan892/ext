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
"""Qwen3.6 image geometry shared by rollout and training.

Images expand to N image_pad tokens using the native engine resize budget.
The native image replacement removes vision_start/vision_end; keep those
sentinels only when MINICPMO_IMAGE_SPAN_DROP_SENTINELS=0 is explicitly set.
The training bounds and M-RoPE use each image grid to separate adjacent images."""
import logging
import os

logger = logging.getLogger(__name__)

# ---- token id（来源：ckpt config.json，tokenizer.json 复核）------------------
VISION_START_TOKEN_ID = 248053  # <|vision_start|>  (config.json vision_start_token_id)
VISION_END_TOKEN_ID = 248054  # <|vision_end|>    (config.json vision_end_token_id)
IMAGE_TOKEN_ID = 248056  # <|image_pad|>      (config.json image_token_id)
VIDEO_TOKEN_ID = 248057  # <|video_pad|>      (config.json video_token_id)
AUDIO_START_TOKEN_ID = 248070  # <|audio_start|>
AUDIO_END_TOKEN_ID = 248071  # <|audio_end|>

# ---- 文本形态的占位符（与 token id 一一对应）--------------------------------
VISION_START_STR = "<|vision_start|>"
VISION_END_STR = "<|vision_end|>"
IMAGE_PAD_STR = "<|image_pad|>"
# 未展开的图像占位符 = chat template / 数据集里的三连串
IMAGE_PLACEHOLDER = VISION_START_STR + IMAGE_PAD_STR + VISION_END_STR

# ---- 视觉几何（来源：vllm-omni 的 Q36_VISION_CONFIG_DICT / Q36_IMAGE_* ）------
Q36_PATCH_SIZE = 16
Q36_SPATIAL_MERGE_SIZE = 2
Q36_TEMPORAL_PATCH_SIZE = 2
Q36_IMAGE_MIN_PIXELS = 65536
Q36_IMAGE_MAX_PIXELS = 16777216

# 展开/收缩的开关。默认开；置 1 回到修复前的行为（只给对照实验用）。
_DISABLE_ENV = "MINICPMO_DISABLE_IMAGE_EXPAND"

# Native image replacements emit pads only; 0 explicitly restores legacy sentinels.
_DROP_SENTINELS_ENV = "MINICPMO_IMAGE_SPAN_DROP_SENTINELS"

_image_processor_cache = None


def build_q36_image_processor():
    """训练侧唯一的图像处理器构造点（与引擎同预算）。

    ``Qwen2VLImageProcessor`` 的默认 ``min_pixels``/``max_pixels`` 是
    ``56*56`` / ``28*28*1280``，比引擎（65536 / 16777216）窄得多：同一张原图
    会被 resize 成不同尺寸，于是 pixel_values、grid_thw、vision token 数三个
    东西同时和引擎不一致。必须显式钉住。
    """
    global _image_processor_cache
    if _image_processor_cache is None:
        try:
            # Transformers 5's default class uses torchvision tensor resize;
            # the serving model uses PIL.Image.resize(BICUBIC).
            from transformers.models.qwen2_vl.image_processing_pil_qwen2_vl import (
                Qwen2VLImageProcessorPil as Qwen2VLImageProcessor,
            )
        except ImportError:
            # Transformers 4's original class already uses PIL.
            from transformers.models.qwen2_vl.image_processing_qwen2_vl import (
                Qwen2VLImageProcessor,
            )

        _image_processor_cache = Qwen2VLImageProcessor(
            patch_size=Q36_PATCH_SIZE,
            temporal_patch_size=Q36_TEMPORAL_PATCH_SIZE,
            merge_size=Q36_SPATIAL_MERGE_SIZE,
            min_pixels=Q36_IMAGE_MIN_PIXELS,
            max_pixels=Q36_IMAGE_MAX_PIXELS,
            image_mean=(0.5, 0.5, 0.5),
            image_std=(0.5, 0.5, 0.5),
        )
    return _image_processor_cache


def vision_tokens_for_grid(grid_thw) -> int:
    """``image_grid_thw`` 的一行 -> vision token 数（= 引擎展开的 pad 数）。"""
    t = int(grid_thw[0])
    h = int(grid_thw[1])
    w = int(grid_thw[2])
    return t * h * w // (Q36_SPATIAL_MERGE_SIZE**2)


def vision_tokens_for_image(image) -> int:
    """单张 PIL/ndarray 图 -> 引擎会展开出的 ``<|image_pad|>`` 个数。

    走的是和 pixel_values 完全相同的 processor 调用，所以这里算出来的 N
    与 ``build_minicpmo_multi_modal_inputs`` 写进 ``image_grid_thw`` 的 N
    不可能不一致。
    """
    out = build_q36_image_processor().preprocess(images=[image], return_tensors="pt")
    return vision_tokens_for_grid(out["image_grid_thw"][0])


Q36_VISION_TOKEN_FACTOR = Q36_PATCH_SIZE * Q36_SPATIAL_MERGE_SIZE  # = 32


def smart_resize_q36(height: int, width: int) -> tuple[int, int]:
    """Qwen2VL 的 smart_resize —— **直接调 transformers 那一份实现**。

    2026-10-14 修正：这里原来是一份**手抄**的 smart_resize，与 transformers 的
    真本有两处不等价 ——

      * 判 min/max 分支用的是**原始** ``h*w``，真本用**取整后**的 ``h_bar*w_bar``；
      * 缩放后本实现用 ``round``，真本缩用 ``floor``、放用 ``ceil``；
      * 真本对 ``max/min > 200`` 会 raise，本实现静默算一个值出来。

    中图完全一致（2544x3231 两边都是 8080，就是 2026-10-13 那张事故图），但
    **>16.7Mpx 的大图本实现高估**（多丢行），**接近/低于 min_pixels 的小图本实现
    低估**（如 980x73 算 62、真值 90，少 31%）—— 后者是危险方向：预算过滤会放行
    实际超预算的行，rollout 侧再报 ``Multimodal prompt produced N tokens``，正是这个
    过滤器被写出来的原因。

    引擎侧（vllm-omni 的 ``_q36_image_smart_resize``）也是 import 同一个
    ``transformers...smart_resize``，训练侧 ``build_q36_image_processor`` 又用同参数
    的 ``Qwen2VLImageProcessor`` —— 调这一份之后，三个口径才是**同一份代码**，
    而不是「三个都算得差不多」。

    真本对极端宽高比（>200）会抛 ``ValueError``；调用方 ``_image_pads_from_header``
    会捕获并回落到「按大图计」，那一行随即被预算过滤丢掉 —— 与它在
    ``__getitem__`` 里同样处理不了这件事是一致的，不会更糟。
    """
    from transformers.models.qwen2_vl.image_processing_qwen2_vl import smart_resize

    return smart_resize(
        int(height),
        int(width),
        factor=Q36_VISION_TOKEN_FACTOR,
        min_pixels=Q36_IMAGE_MIN_PIXELS,
        max_pixels=Q36_IMAGE_MAX_PIXELS,
    )


def vision_tokens_for_size(height: int, width: int) -> int:
    """**只凭原图尺寸**算展开后的 pad 数（不解码像素）。

    2026-10-13 加：数据集侧要在加载期判断「这一行的媒体展开后会不会超过
    rollout.prompt_length」，对 9 万行逐张解码像素太贵，而 pad 数只取决于
    resize 后的网格：``(h_bar/32) * (w_bar/32)``。与
    :func:`vision_tokens_for_image`（真处理器）在真机图上逐张对齐
    （2544x3231 -> 8080，1014x2570 -> 2560，620x874 -> 513），
    由 ``tests/qwen3_6_whisper/test_mm_budget_filter.py`` 钉住。
    """
    h_bar, w_bar = smart_resize_q36(height, width)
    return (h_bar // Q36_VISION_TOKEN_FACTOR) * (w_bar // Q36_VISION_TOKEN_FACTOR)


def render_expanded_image_placeholder(image) -> str:
    """Render the exact final image token sequence expected by the native engine.

    The native replacement consumes the compact vision triad and emits N pads.
    Pre-expansion keeps rollout and training lengths equal. The rollout hook
    compacts these spans using native per-item metadata before applying native
    updates, preserving their embedding masks and handling compact audio too.
    MINICPMO_DISABLE_IMAGE_EXPAND=1 retains the compact placeholder for diagnosis;
    MINICPMO_IMAGE_SPAN_DROP_SENTINELS=0 selects the legacy sentinel format."""
    if os.environ.get(_DISABLE_ENV, "0") == "1":
        return IMAGE_PLACEHOLDER

    n = vision_tokens_for_image(image)
    pads = IMAGE_PAD_STR * n
    if os.environ.get(_DROP_SENTINELS_ENV, "1") == "1":
        return pads
    return f"{VISION_START_STR}{pads}{VISION_END_STR}"


def flatten_images(images) -> list:
    """把 ``multi_modal_data['images']`` 归一成 ``list[PIL]``。"""
    flat = []

    def _walk(x):
        if x is None:
            return
        if isinstance(x, (list, tuple)):
            for sub in x:
                _walk(sub)
            return
        flat.append(x)

    _walk(images)
    return flat


def _placeholder_count(prompt_ids) -> int:
    """数出 prompt 里未展开的 ``<|vision_start|><|image_pad|><|vision_end|>`` 三元组个数。"""
    n = 0
    i = 0
    total = len(prompt_ids)
    while i + 2 < total:
        if (
            prompt_ids[i] == VISION_START_TOKEN_ID
            and prompt_ids[i + 1] == IMAGE_TOKEN_ID
            and prompt_ids[i + 2] == VISION_END_TOKEN_ID
        ):
            n += 1
            i += 3
        else:
            i += 1
    return n


def expand_image_placeholders(prompt_ids, images):
    """Expand compact image triads with the same geometry as the native engine.

    This fallback handles text-only placeholder construction. Already expanded
    prompts pass through unchanged. Images must match placeholder order exactly.
    By default the native replacement emits pads without boundary sentinels."""
    if os.environ.get(_DISABLE_ENV, "0") == "1":
        return list(prompt_ids), 0

    drop_sentinels = os.environ.get(_DROP_SENTINELS_ENV, "1") == "1"

    count = _placeholder_count(prompt_ids)
    if count == 0:
        return list(prompt_ids), 0

    if not images:
        raise RuntimeError(
            f"prompt contains {count} unexpanded image placeholder(s) but "
            "multi_modal_data carries no images. The vision span cannot be sized, and "
            "training would silently run without the image. Set "
            f"{_DISABLE_ENV}=1 to accept that (text-only debugging only)."
        )

    flat = flatten_images(images)
    if len(flat) != count:
        raise RuntimeError(
            f"prompt has {count} image placeholder(s) but multi_modal_data carries "
            f"{len(flat)} image(s). Placeholder order and media order must agree; "
            "guessing here is what makes the vision embeddings land in the wrong slot."
        )

    expanded = []
    img_idx = 0
    i = 0
    total = len(prompt_ids)
    while i < total:
        if (
            i + 2 < total
            and prompt_ids[i] == VISION_START_TOKEN_ID
            and prompt_ids[i + 1] == IMAGE_TOKEN_ID
            and prompt_ids[i + 2] == VISION_END_TOKEN_ID
        ):
            n = vision_tokens_for_image(flat[img_idx])
            img_idx += 1
            if drop_sentinels:
                expanded.extend([IMAGE_TOKEN_ID] * n)
            else:
                expanded.append(VISION_START_TOKEN_ID)
                expanded.extend([IMAGE_TOKEN_ID] * n)
                expanded.append(VISION_END_TOKEN_ID)
            i += 3
        else:
            expanded.append(prompt_ids[i])
            i += 1

    return expanded, count


# ---------------------------------------------------------------------------
# 诊断：把「模型看不见图」与「复读」这两类静默失败变成可 grep 的一行
# ---------------------------------------------------------------------------
# 放在这里而不是新开一个模块：本模块已经独占 token id 表，下面两个判据用的都是
# 同一张表，挪出去就要么重复常量、要么在 CPU 测试里多铺一层 import 桩。
# 纯 stdlib（只用到本文件顶部的常量），可被 tests/ 按源文件直接加载。
#
# 为什么值得单独做：这两件事的失效形态都不是崩，而是「数字慢慢不对」——
#   * 展开号令没生效（prompt 里还留着字面 <image>，或哨兵只夹着 1 个 pad）
#     → 训练前向的 image_bound 为空 → 模型看不到图 → 开始编内容（幻觉）；
#   * response 在写出最终答案之前被长度上限截断 → 整条 rollout 判 0 分；
#   * response 退化成同一个 n-gram 连续重复（`平安、平安、平安…`）→ 通常与
#     「看不到图」同时出现，但两者必须分开计数，否则永远分不清因果。
# 三者都只在日志里出现，不会改变任何行为。

_RAW_IMAGE_TOKEN_ID = 248078  # <image>：字面占位符，展开完成后必须是 0 个

# 一行日志的开/关（默认开）。置 0 只关打印，判据与计数仍在。
_DIAG_ENV = "MINICPMO_ROLLOUT_DIAG"


def diag_enabled():
    """诊断行是否打印（默认打印）。置 ``MINICPMO_ROLLOUT_DIAG=0`` 关掉。"""
    return os.environ.get(_DIAG_ENV, "1") != "0"


# ---- 文本层的媒体指纹（判「这次调用带媒体吗」，纯 stdlib，可单测）-------------
# 用在哪：``processor._template_diag_once`` 是「每进程一条」的一次性物证，判据
# 必须是「这段文本里有媒体占位符」，不能是「messages 的形态」——``doc2len`` 的
# 冒烟测试也是一段 str，形态分不开这两者。2026-10-10 就是因为判据取错，25 个
# 进程把一次性物证全花在了一段 4 字符的纯文本上，真正的问题一次都没被回答。
MEDIA_MARKERS = ("<|image_pad|>", "<|audio_start|>", "<audio>", "<image>")


def carries_media(text) -> bool:
    """这段（已扁平化的）文本里有媒体占位符吗。非 str 一律 False。"""
    return isinstance(text, str) and any(marker in text for marker in MEDIA_MARKERS)


def count_media_markers(text):
    """文本里各类媒体占位符的计数；非 str 返回 ``None``（``tokenize=True`` 时没有文本）。

    ``image_pad`` 是判「展开生效没有」的那一个数：文本层展开成功 → ≈ grid 算出的
    N（几十~几千）；紧凑三连串 → 正好 1。``literal_image`` 是**未展开**的字面
    ``<image>``，展开后必须是 0。
    """
    if not isinstance(text, str):
        return None
    return {
        "image_pad": text.count(IMAGE_PAD_STR),
        "vision_start": text.count(VISION_START_STR),
        "audio_start": text.count("<|audio_start|>"),
        "literal_image": text.count("<image>"),
    }


def _as_int_list(ids):
    """把 prompt_ids 统一成 python int 列表。

    传进来的可能是 torch.Tensor（引擎侧）或 list，``Tensor.count(x)`` 是逐元素
    比较、不是计数，直接调用会得到一个张量而不是数字 —— 诊断代码绝不能因为
    这种原因给出一个看着像对的错数。

    张量优先走 ``tolist()``：逐元素 ``int(x)`` 在 NPU 上是一次同步一次设备读取，
    一条 4K 的 prompt 就是 4000 次 —— 诊断代码不许把主路径拖慢。
    """
    tolist = getattr(ids, "tolist", None)
    if callable(tolist):
        try:
            return [int(x) for x in tolist()]
        except Exception:  # noqa: BLE001 - 退化到下面的通用路径
            pass
    if isinstance(ids, (list, tuple)):
        return [int(x) for x in ids]
    try:
        return [int(x) for x in ids]
    except TypeError:
        return []


def image_grounding(prompt_ids):
    """按 token 判定「这张图模型到底看不看得见」。

    返回 dict，``verdict`` 四选一：

      ``ok``            有 image_pad 且两端哨兵齐全：文本层展开已完成，
                        训练侧 ``image_bound`` 能圈出这段 span，引擎侧
                        scatter 的位置也在。
      ``unexpanded``    还留着字面 ``<image>``，或还有「哨兵夹着 1 个 pad」的
                        三连串：展开号令没生效。模型看到的是一个孤立 token /
                        1 个 pad，等于没有图 —— 幻觉的第一嫌疑。
      ``no_sentinels``  有 pad 但哨兵被吃掉了（``MINICPMO_IMAGE_SPAN_DROP_SENTINELS=1``
                        的形态）。长度可能仍对齐，但 span 边界只能靠扫 pad 推，
                        与引擎的约定不同，值得在日志里区分出来。
      ``no_image``      一个视觉 token 都没有：纯文本 / 纯音频样本，不是错误。
    """
    ids = _as_int_list(prompt_ids)
    raw = ids.count(_RAW_IMAGE_TOKEN_ID)
    pads = ids.count(IMAGE_TOKEN_ID)
    starts = ids.count(VISION_START_TOKEN_ID)
    ends = ids.count(VISION_END_TOKEN_ID)
    spans = _placeholder_count(ids)

    if raw or spans:
        verdict = "unexpanded"
    elif pads and ((starts and ends) or os.environ.get(_DROP_SENTINELS_ENV, "1") == "1"):
        verdict = "ok"
    elif pads:
        verdict = "no_sentinels"
    else:
        verdict = "no_image"

    return {
        "verdict": verdict,
        "raw_image": raw,
        "image_pads": pads,
        "vision_start": starts,
        "vision_end": ends,
        "unexpanded_spans": spans,
    }


def grounding_line(prompt_ids):
    """``image_grounding`` 的一行版，带「不 ok 就喊」的前缀。"""
    g = image_grounding(prompt_ids)
    body = (
        f"{g['verdict']}(raw_image={g['raw_image']} pads={g['image_pads']} "
        f"vs={g['vision_start']} ve={g['vision_end']} unexpanded={g['unexpanded_spans']})"
    )
    if g["verdict"] in ("unexpanded", "no_sentinels"):
        return "!! " + body
    return body


def longest_repeat_run(seq, ng=2, min_repeats=4):
    """最长「同一个 n-gram 连续重复」的段落。

    复读在 token 上的形态就是同一个 2-gram 连出几十次（``平安、平安、平安…``）。
    ``ng=1`` 会误报（合法文本里同一个字连出两次很常见），所以默认 2-gram、
    至少连着 4 次才算。``seq`` 可以是 token id 列表，也可以直接是字符串
    （按字符比）。

    Returns:
        ``(pattern, repeats, start)``，没有达到阈值则 ``None``。
        ``pattern`` 是 tuple（字符串输入时是字符 tuple）。
    """
    items = list(seq)
    n = len(items)
    if ng < 1 or n < ng * min_repeats:
        return None

    best = None
    i = 0
    while i + ng <= n:
        pat = tuple(items[i : i + ng])
        repeats = 1
        j = i + ng
        while j + ng <= n and tuple(items[j : j + ng]) == pat:
            repeats += 1
            j += ng
        if repeats >= min_repeats and (best is None or repeats > best[1]):
            best = (pat, repeats, i)
        i = j if repeats > 1 else i + 1
    return best


def repeat_line(seq, ng=2, min_repeats=4):
    """``longest_repeat_run`` 的一行版；没到阈值返回 ``None``。"""
    hit = longest_repeat_run(seq, ng=ng, min_repeats=min_repeats)
    if hit is None:
        return None
    pat, repeats, start = hit
    rendered = "".join(pat) if pat and isinstance(pat[0], str) else ",".join(str(x) for x in pat)
    return f"repeat={rendered!r}x{repeats}@{start}"


def think_closed(text):
    """response 是否闭合了 ``</think>``。

    没闭合 = 这条 rollout 在写出最终答案之前就停了（长度上限、stop 序列、
    或者模型自己退化）。GenRM 的 ``extract_final_answer`` 此时剥不出任何东西，
    整条答案等于半截思考过程 —— 判 0 分是必然的，但日志里一直看不出来。
    """
    return "</think>" in (text or "")
