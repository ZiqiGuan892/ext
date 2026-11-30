"""
自定义 reward 函数

通过 config 的 custom_reward_function 路径加载：
  reward:
    custom_reward_function:
      path: pkg://verl_omni_ext.reward.functions
      name: compute_score

verl 通过 load_extern_object(path, name) 加载，和 data.custom_cls 同一机制。

omni_mix 数据集没有 rule-based reward function（verl 的 default_compute_score
对 data_source='omni_mix' 抛 NotImplementedError）。本函数为 omni_mix 提供
一个粗粒度的字符 2-gram Dice 相似度 reward，用于「跑通流程」场景：
  - RM_ENABLE=0（不走 GenRM 判官）时，走本函数给非零 reward
  - RM_ENABLE=1（走 GenRM 判官）时，不走本函数（genrm_verifier 自带 similarity fallback）

相似度实现复用 genrm_verifier._lexical_similarity 的逻辑（字符 2-gram Dice），
保持两路径口径一致：判官塌缩时的 fallback 与无判官时的 rule-based 给同一个分。
"""
import logging
from typing import Any

logger = logging.getLogger(__name__)


def _lexical_similarity(ground_truth: str, answer: str) -> float:
    """字符 2-gram Dice 系数 —— 粗粒度语义相似度。

    与 ``verl_omni_ext.reward.genrm_verifier._lexical_similarity`` 逐字一致：
    把两个字符串都去掉空白、小写化、切成字符 2-gram 集合，算 Dice = 2|A∩B|/(|A|+|B|)。

    为什么用字符 2-gram Dice（而不是词嵌入/编辑距离）：
      · 零依赖（stdlib）、对中英混排都成立、rollout 被打断的答案不会抛错；
      · Dice 同时度量覆盖与噪声，2-gram 对中文近似「字的搭配」，
        「张小龙」这种关键实体只要出现就能贡献交集；
      · 它只是**粗分**：用于把「恒 0 死锁」变成「有梯度的高低差」，
        不用于替代 judge —— 判官能出分时永远优先判官。

    已知代价（明确接受）：长参考答案 vs 短正确回答的 Dice 偏低（GT 的冗余描写
    没有对应物）；语义改写（同义不同字）量不出来。所以 reward_extra_info 里
    会记 ``scorer=similarity``，在指标里保持可见 —— 它始终是"降级信号"，
    不是"判过的分"。
    """
    def _grams(s: str) -> set:
        s = "".join(ch for ch in (s or "").lower() if not ch.isspace())
        if not s:
            return set()
        if len(s) == 1:
            return {s}
        return {s[i:i + 2] for i in range(len(s) - 1)}

    g_gt, g_ans = _grams(ground_truth), _grams(answer)
    if not g_gt or not g_ans:
        return 0.0
    inter = len(g_gt & g_ans)
    return 2.0 * inter / (len(g_gt) + len(g_ans))


def compute_score(data_source: str, solution_str: str, **kwargs) -> float:
    """默认 reward 函数

    Args:
        data_source: 数据集名（如 'omni_mix'、'openai/gsm8k' 等）
        solution_str: 模型输出（rollout 解码后的字符串）
        **kwargs: 额外参数（ground_truth 等）

    Returns:
        float: reward 分数，范围 [0.0, 1.0]

    分发逻辑：
      - ``omni_mix``：字符 2-gram Dice 相似度（本函数存在的理由）
      - 其他 data_source：精确匹配 + 词级部分匹配（历史行为，保留兼容）

    omni_mix 走相似度而非精确匹配的原因：OmniMix 数据集的 ground_truth
    是自然语言参考答案（不是 gsm8k 的 ``#### 数字``），精确匹配几乎永远 0；
    相似度能给「有梯度的高低差」，让 GSPO 优势非零、至少有可学的信号。
    """
    ground_truth = kwargs.get("ground_truth", "")
    if not ground_truth:
        return 0.0

    # omni_mix：字符 2-gram Dice 相似度（与 genrm_verifier 的 similarity fallback 同口径）
    if data_source == "omni_mix":
        return _lexical_similarity(str(ground_truth), solution_str)

    # 其他 data_source：保留历史行为（精确匹配 + 词级部分匹配）
    # 精确匹配
    if solution_str.strip() == ground_truth.strip():
        return 1.0

    # 部分匹配
    overlap = len(set(solution_str.split()) & set(ground_truth.split()))
    total = len(set(ground_truth.split()))
    return overlap / total if total > 0 else 0.0


def audio_quality_score(data_source: str, solution_str: str, **kwargs) -> float:
    """音频质量 reward 函数

    用于 omni 模型的音频输出评估。
    可与 AudioQualityRewardManager 配合使用。
    """
    from verl_omni_ext.reward.managers import AudioQualityRewardManager

    generated_audio = kwargs.get("generated_audio")
    target_audio = kwargs.get("target_audio")

    if generated_audio is None or target_audio is None:
        logger.warning("audio_quality_score: missing audio data, returning 0")
        return 0.0

    manager = AudioQualityRewardManager()
    return manager.compute_reward(generated_audio, target_audio)


def multimodal_reward(data_source: str, solution_str: str, **kwargs) -> float:
    """多模态加权 reward

    结合文本 + 音频 + 视觉的加权 reward。
    """
    text_weight = kwargs.get("text_weight", 0.5)
    audio_weight = kwargs.get("audio_weight", 0.3)
    video_weight = kwargs.get("video_weight", 0.2)

    text_score = compute_score(data_source, solution_str, **kwargs)
    audio_score = audio_quality_score(data_source, solution_str, **kwargs)
    # video_score = ... 省略

    return text_weight * text_score + audio_weight * audio_score
