"""多模态塔「冻 / 训」的唯一判据（stdlib，可单测）。

为什么要把这么一小段逻辑单独拎出来
----------------------------------
ckpt README（``Qwen3.6-35B-A3B-whisper-0814-rl``）把要求写死了：

    「视觉侧未对齐 … Qwen 的 ``visual.merger``（30.7M）是训来喂 Qwen 的 LLM 的，
      MiniCPM 的 LLM 没见过它的输出空间。维度对、能跑、不报错，但语义错配 ——
      **训练时 ``model.visual.merger`` 必须解冻**，否则视觉那一路永远是错的而
      loss 看不出来。」

而本仓库里**有两处**会去动 ``model.visual`` 的 ``requires_grad``，且默认都朝
「冻」的方向用力：

1. ``thinker_adapter._configure_multimodal_encoders`` —— 读 ``MINICPMO_TUNE_VISION``，
   默认 0（全冻）；
2. ``precompute.patch_precomputed_embeddings`` —— 在 ``MINICPMO_USE_PRECOMPUTE=1``
   （**默认 0，不走 precompute**）且 cache 目录存在时跑，且在 ①之后；它现在也问同一个
   判据，不再无条件整段冻结（2026-10-10 修的那处静默覆盖）。

于是「设了开关却发现 census 里 trainable 还是 0.0M」有两种成因，光看日志分不出来。
本模块把判据收敛成一处：两个调用点都问同一个函数，谁否决了谁必须打印出来。

取值
----
``MINICPMO_TUNE_VISION``（worker env，``MINICPMO_`` 前缀走 runtime_env 注入）::

    0 / false / 未设     → off     整段冻（默认，保持现状）
    merger / merger_only → merger  只解冻 model.visual.merger.*（README 点名的那个，30.7M）
    1 / true / all       → all     整座塔解冻（含 blocks，446.6M）

``MINICPMO_TUNE_AUDIO``：布尔，默认 0。音频塔（``apm``/Whisper-medium）是从
ckpt 加载的**已对齐**权重（MiniCPM 自己的），没有「LLM 没见过它输出空间」的问题，
所以默认冻着是对的 —— 打开它只会多花显存。

未知取值一律 ``raise``（fail-fast）：这个开关只在 actor 模型加载时读一次，读错就
死在启动几分钟内，比「打了 40 分钟发现视觉那一路根本没在学」便宜得多。详见
CLAUDE.md「静默失败比崩溃贵」。
"""

import os

VISION_TUNE_ENV = "MINICPMO_TUNE_VISION"
AUDIO_TUNE_ENV = "MINICPMO_TUNE_AUDIO"

# 三种模式（字符串常量，日志里直接打印原值）
VISION_OFF = "off"
VISION_MERGER = "merger"
VISION_ALL = "all"

# 视觉塔在 module 下的路径前缀；merger 是它的子模块
VISUAL_PREFIX = "model.visual"
MERGER_GROUP = "merger"

_OFF_VALUES = {"", "0", "false", "no", "off", "none", "freeze", "frozen"}
_MERGER_VALUES = {"merger", "merger_only", "merger-only", "mergeronly", "merge"}
_ALL_VALUES = {"1", "true", "yes", "on", "all", "full", "tune", "whole", "tower"}


def vision_tune_mode(raw=None) -> str:
    """把 ``MINICPMO_TUNE_VISION`` 的原始值解析成 ``off`` / ``merger`` / ``all``。

    Args:
        raw: 原始字符串；``None`` 时读 ``os.environ``。

    Raises:
        ValueError: 取值既不是「关」也不是「merger」也不是「全开」。
    """
    if raw is None:
        raw = os.environ.get(VISION_TUNE_ENV)
    if raw is None:
        return VISION_OFF
    value = str(raw).strip().lower()
    if value in _OFF_VALUES:
        return VISION_OFF
    if value in _MERGER_VALUES:
        return VISION_MERGER
    if value in _ALL_VALUES:
        return VISION_ALL
    raise ValueError(
        f"{VISION_TUNE_ENV}={raw!r} 不是合法取值。"
        f"可用：0/false（冻，默认）、merger（只解冻 model.visual.merger，README 点名的那一个）、"
        f"1/true/all（整座视觉塔）。"
        f"这里故意 raise 而不是猜一个默认值 —— 猜错会让视觉那一路静默地不学。"
    )


def audio_tune_enabled(raw=None) -> bool:
    """``MINICPMO_TUNE_AUDIO`` 是否为真（宽松解析：1/true/yes/on）。"""
    if raw is None:
        raw = os.environ.get(AUDIO_TUNE_ENV)
    if raw is None:
        return False
    return str(raw).strip().lower() in _ALL_VALUES


def merger_full_name(visual_prefix: str = VISUAL_PREFIX, merger_group: str = MERGER_GROUP) -> str:
    """merger 子模块的完整点号名，例如 ``model.visual.merger``。"""
    return f"{visual_prefix}.{merger_group}"


def visual_param_trainable(
    name: str,
    mode: str,
    visual_prefix: str = VISUAL_PREFIX,
    merger_group: str = MERGER_GROUP,
) -> bool:
    """给定参数的全名，判断在 ``mode`` 下它该不该 ``requires_grad=True``。

    ``name`` 是 ``module.named_parameters()`` 的名字（如
    ``model.visual.merger.mlp.0.weight``、``model.visual.blocks.0.attn.qkv.weight``）。
    只按**前缀 + 点号**匹配，不做子串匹配 —— ``model.visual.merger_pool.weight``
    这类名字不能因为含 "merger" 就被判成合并层。
    """
    prefix = visual_prefix + "."
    if not name.startswith(prefix):
        return False
    if mode == VISION_ALL:
        return True
    if mode == VISION_MERGER:
        full = merger_full_name(visual_prefix, merger_group)
        # 完整名本身也要算（merger 万一是个裸 Parameter 而不是子模块）
        return name == full or name.startswith(full + ".")
    return False


def visual_submodule_trainable(sub_name: str, mode: str, merger_group: str = MERGER_GROUP) -> bool:
    """``_groups_under`` 那种「下一层名字」粒度上的判断（``merger`` / ``blocks`` / …）。"""
    if mode == VISION_ALL:
        return True
    if mode == VISION_MERGER:
        return sub_name == merger_group
    return False


def apply_vision_policy(
    visual_sub,
    mode: str,
    visual_prefix: str = VISUAL_PREFIX,
    merger_group: str = MERGER_GROUP,
):
    """按 ``mode`` 设置 ``visual_sub`` 内每个参数的 ``requires_grad``。

    两个调用点（``thinker_adapter`` 与 ``precompute``）都用这一个实现 ——
    「谁冻的、谁解冻的」只有一份代码，日志里的 ``trainable=`` 数也只有一个来源。

    Returns:
        ``(trainable, frozen)``，单位是 element（不是参数张量个数）。
    """
    trainable = frozen = 0
    for sub_name, p in visual_sub.named_parameters():
        want = visual_param_trainable(f"{visual_prefix}.{sub_name}", mode, visual_prefix=visual_prefix)
        p.requires_grad_(want)
        n_elem = p.numel()
        if want:
            trainable += n_elem
        else:
            frozen += n_elem
    return trainable, frozen


def describe_vision_mode(mode: str) -> str:
    """日志用的一句话（原文会进 census / 冻结告警，改它等于改排障指纹）。"""
    if mode == VISION_ALL:
        return "整座视觉塔解冻（含 blocks，446.6M）"
    if mode == VISION_MERGER:
        return "只解冻 model.visual.merger（README 点名项，30.7M），blocks 保持冻结"
    return "整段冻结（默认）"
