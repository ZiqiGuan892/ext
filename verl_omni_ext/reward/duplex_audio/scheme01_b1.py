"""Online B1: behavior gate plus correctness/length quality, user revision 2026-11-13."""
from copy import deepcopy
from dataclasses import replace
import math

from .reward_plugin import RewardOutput
from .scheme01_reward import RewardUnavailable, validated_context, evaluate as evaluate_behavior
from .scheme01_http import submit


CONTRACT = 'B1_correctness70_length30_bonus50_v1'
BEHAVIOR_CONTRACT = 'b_with_B1_diagnostics_v1'


def length_score(tokens):
    if type(tokens) is not int or tokens < 0:
        raise ValueError('[Reward] Expected a nonnegative integer body token count')
    return max(0., min(1., (512 - tokens) / 256.))


def combine(b, correctness, tokens, *, not_applicable=False):
    if type(b) not in (int, float) or b not in (0, 1):
        raise RewardUnavailable('[Reward] Missing binary behavior')
    if b == 0:
        return 0., None
    if not_applicable:
        return float(b), None  # explicit content NA retains behavior, no invented Q
    if type(correctness) not in (int, float) or not math.isfinite(correctness) or not 0 <= correctness <= 1:
        raise RewardUnavailable('[Reward] Missing normalized correctness')
    q = .7 * correctness + .3 * length_score(tokens)
    return b * (1 + .5 * q), q


def evaluate(sample, *, interruption_judge=None, behavior_judge=None, quality_judge=None, tokenizer=None, diagnostics_only=False):
    # TODO
    from data_engine.worldseek import classification_payload, worldseek_payload, validate_worldseek
    envelope = validated_context(sample)
    base = evaluate_behavior(sample, interruption_judge=interruption_judge, behavior_judge=behavior_judge)
    diagnostics = dict(base.diagnostics, reward_contract=CONTRACT, behavior_reward=base.reward,
        used_for_training='target_event_B1', content_quality_used_for_training=base.reward == 1,
        formula='b*(1+0.5Q); Q=0.7*correctness/5+0.3*length_score',
        length_scope='concatenated_window_body_text_model_tokenizer_no_special_tokens',
        quality_normalized=None, correctness_normalized=None, body_tokens=None, length_score=None)
    if tokenizer is not None:
        body = ''.join(d['text'] for d in envelope['trajectory']['decisions'] if d['phase'] == 'window')
        count = len(tokenizer.encode(body, add_special_tokens=False))
        diagnostics.update(body_tokens=count, length_score=length_score(count))
    if base.reward == 0:
        return RewardOutput(0., dict(diagnostics, B1=0., quality_status='not_needed_behavior_zero'))
    if envelope['ground_truth'].get('evaluation', {}).get('expected_tag') == 'C_RESUME':
        return RewardOutput(base.reward, dict(diagnostics, B1=base.reward,
            quality_status='not_applicable', content_quality_used_for_training=False))
    if quality_judge is None or tokenizer is None:
        raise RewardUnavailable('B1 requires the original quality judge and model tokenizer')
    try:
        trajectory, gt = envelope['trajectory'], envelope['ground_truth']
        typed_payload = classification_payload(gt)
        typed, typed_signature = quality_judge.call(typed_payload, 'question_types')
        validate_worldseek(typed, typed_payload, 'question_types')
        types = {e['event_id']: e for e in typed['events']}
        payload = worldseek_payload(trajectory, gt, types)
        content, signature = quality_judge.call(payload, 'worldseek')
        validate_worldseek(content, payload, 'worldseek')
        event = next(e for e in content['events'] if e['event_id'] == envelope['target_event_id'])
        count = diagnostics['body_tokens']
        value = event['scores']['correctness_or_reasonableness']['score']
        correctness = None if value is None else value / 5.
        reward, q = combine(base.reward, correctness, count, not_applicable=event['not_applicable'])
        diagnostics.update(quality_status='not_applicable' if event['not_applicable'] else 'scored',
            quality_normalized=q, correctness_normalized=correctness, body_tokens=count,
            length_score=length_score(count), quality_judgment=event, quality_signature=signature,
            question_types_signature=typed_signature)
        diagnostics['B1'] = reward
        return RewardOutput(reward, diagnostics)
    except (RewardUnavailable, RuntimeError, TimeoutError) as exc:
        if not diagnostics_only:
            raise
        # Auxiliary quality unavailability must not invalidate an already valid b.
        return RewardOutput(base.reward, dict(diagnostics, B1=None, quality_status='unavailable',
            quality_error_type=type(exc).__name__, content_quality_used_for_training=False))


def score(sample, http_config):
    validated_context(sample)
    context = deepcopy(sample.context)
    context['reward_contract'] = CONTRACT
    return submit(replace(sample, context=context), http_config)


def score_behavior(sample, http_config):
    """Return b to the optimizer, preserving B1 components for observability."""
    validated_context(sample)
    context = deepcopy(sample.context)
    context['reward_contract'] = BEHAVIOR_CONTRACT
    return submit(replace(sample, context=context), http_config)


def behavior_output(output):
    return RewardOutput(output.diagnostics['behavior_reward'], dict(output.diagnostics,
        reward_contract=BEHAVIOR_CONTRACT, B1=output.diagnostics.get('B1',output.reward),
        used_for_training='target_event_binary_only', content_quality_used_for_training=False))
