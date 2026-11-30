"""C: behavior-gated 60% behavior, 20% legal timing, 20% quality."""
from copy import deepcopy
from dataclasses import replace

from .reward_plugin import RewardOutput
from .scheme01_reward import RewardUnavailable, validated_context
from .scheme01_b02 import validated_timing, finite
from .scheme01_b1 import evaluate as evaluate_quality
from .scheme01_http import submit

CONTRACT = 'C_gated_behavior60_timing20_quality20_correction_v2'

def combine(b, timing, quality, *, not_applicable=False):
    if not finite(b) or b not in (0, 1):
        raise RewardUnavailable('[Reward] Missing binary behavior')
    if not finite(timing) or not 0 <= timing <= 1:
        raise RewardUnavailable('[Reward] Missing timing score')
    if b == 0:
        return 0.
    if not_applicable:
        return .6 + .2 * timing
    if not finite(quality) or not 0 <= quality <= 1:
        raise RewardUnavailable('[Reward] Missing applicable quality score')
    return .6 + .2 * timing + .2 * quality

def valid_reward(value):
    return finite(value) and (value == 0 or .6 - 1e-7 <= value <= 1. + 1e-7)

def evaluate(sample, *, interruption_judge=None, behavior_judge=None, quality_judge=None, tokenizer=None):
    timing = validated_timing(sample)
    base = evaluate_quality(sample, interruption_judge=interruption_judge, behavior_judge=behavior_judge,
                            quality_judge=quality_judge, tokenizer=tokenizer)
    d = base.diagnostics
    b, q = d['behavior_reward'], d['quality_normalized']
    na = d['quality_status'] == 'not_applicable'
    reward = combine(b, timing['score'], q, not_applicable=na)
    return RewardOutput(reward, dict(d, reward_contract=CONTRACT, C=reward,
        behavior_contribution=.6 * b, timing_score=timing['score'], timing_bonus=.2 * b * timing['score'],
        quality_bonus=.2 * b * q if q is not None else 0.,
        timing_status=timing['status'], timing_extra_wait_units=timing['extra_wait_units'],
        timing_latency_ms=timing['latency_ms'], timing=timing,
        formula='b*(0.6+0.2T+0.2Q); Q=0.7*correctness/5+0.3*length_score',
        used_for_training='target_binary_gated_timing_quality'))

def score(sample, http_config):
    validated_context(sample)
    validated_timing(sample)
    context = deepcopy(sample.context); context['reward_contract'] = CONTRACT
    return submit(replace(sample, context=context), http_config)
