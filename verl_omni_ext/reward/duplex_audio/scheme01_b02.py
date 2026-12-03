"""b02: binary behavior gated legal response-onset timing.

Content correctness is not a timing gate. This is a media-clock/control proxy,
not the original B2 effective-semantic/acoustic response measurement.
"""
from copy import deepcopy
from dataclasses import replace
import math

from .reward_plugin import RewardOutput
from .scheme01_reward import RewardUnavailable, validated_context, evaluate as evaluate_behavior
from .scheme01_http import submit

CONTRACT = 'b02_gated_binary70_legal_speak30_v3'
BEHAVIOR_WEIGHT = 0.7
BONUS = 0.3
SPEAK = 248089


def onset_audit(sample, unit_index):
    """Read the units on either side of the scorer's actual onset from the native receipt."""
    envelope = sample.context['scheme01']
    decisions = envelope['trajectory']['decisions']
    start, stop = envelope['shared_prefix_units'], envelope['stop_unit']
    focus = {start, stop} if unit_index is None else {unit_index - 1, unit_index, unit_index + 1}
    events = {e['audit']['unit_index']: e for e in sample.events if e.get('audit')}
    actions = {i: [] for i in focus}
    window_loss_tokens = 0
    for action in sample.actions:
        i = action['unit_index']
        if start <= i <= stop and action['loss_mask']:
            window_loss_tokens += 1
        if i in focus:
            actions[i].append(action)
    units = []
    for i in sorted(focus):
        if not 0 <= i < len(decisions):
            continue
        d = decisions[i]
        audit = events[i]['audit']
        obs = audit['input_token_ids']
        units.append(dict(unit=i, phase=d['phase'], kind=d['kind'], turn_eos=d['turn_eos'],
                          body=d['text'][:96], input_tail=obs[-8:],
                          emitted_ids=d['token_ids'], sampled=[a['sampled'] for a in actions[i]],
                          loss_mask=[a['loss_mask'] for a in actions[i]], force_listen=audit['forced']))
    return dict(sample_id=sample.sample_id, member=sample.member, window=[start, stop],
                window_loss_tokens=window_loss_tokens, onset_unit=unit_index, units=units)


def event_clock(unit):
    return (unit + 1) * 960 + (0 if (unit + 1) % 31 == 0 else 80)


def finite(value):
    return type(value) in (int, float) and math.isfinite(value)


def combine(b, timing_score):
    if not finite(b) or b not in (0, 1):
        raise RewardUnavailable('[Reward] Missing binary behavior')
    if not finite(timing_score) or not 0 <= timing_score <= 1:
        raise RewardUnavailable('[Reward] Missing b02 timing score')
    return float(b * (BEHAVIOR_WEIGHT + BONUS * timing_score))


def valid_reward(value):
    # Behavior-zero rewards are exactly zero; timing is behavior-gated.
    # The trainer reads rm_scores back from float32 tensors.
    return finite(value) and (value == 0 or BEHAVIOR_WEIGHT - 1e-7 <= value <= BEHAVIOR_WEIGHT + BONUS + 1e-7)


def response_timing(trajectory, opportunity, evaluation=None):
    """Pure clock/turn logic, also usable for frozen-data diagnostics.

    Missing metadata raises; observed silence/early speech has T=0. A new
    answer must be structurally separate from the inherited old turn. Empty
    speak chunks cannot move the rewarded onset ahead of the first body chunk.
    """
    kind = opportunity['kind']
    result = dict(score=0., status=None, ready_ms=None, ready_basis=None,
                  first_legal_unit=None, onset_unit=None, onset_ms=None,
                  extra_wait_units=None, latency_ms=None, acoustic_onset_ms=None,
                  clock='native_media_available_960ms_lookahead80_segment31',
                  semantic_correctness_required=False, used_for_training=True)
    if kind == 'u2o' or (evaluation or {}).get('expected_tag') == 'C_RESUME':
        return dict(result, status='not_applicable_no_new_reply', used_for_training=False)
    if kind not in ('interruption', 'semantic_pause', 'semantic_complete'):
        raise RewardUnavailable('[Reward] Unsupported b02 event kind')
    start, end = opportunity.get('start_ms'), opportunity.get('end_ms')
    if not finite(start) or not finite(end) or not 0 <= start <= end:
        raise RewardUnavailable('[Reward] Missing valid target input boundaries')
    if kind in ('semantic_pause', 'semantic_complete'):
        ready_s = (opportunity.get('event_annotation') or {}).get('semantic_complete_at_s')
        if not finite(ready_s):
            raise RewardUnavailable('[Reward] Missing annotated semantic completion; do not invent timing')
        ready = ready_s * 1000
        basis = 'annotated_semantic_complete'
    else:
        ready, basis = end, 'conservative_target_user_audio_end'
    if not start <= ready <= end + 1e-6:
        raise RewardUnavailable('[Reward] Semantic completion outside the target utterance')
    decisions = [d for d in trajectory['decisions'] if d['phase'] != 'context_flush']
    if not decisions or [d['unit_index'] for d in decisions] != list(range(len(decisions))):
        raise RewardUnavailable('[Reward] Missing native decision units')
    if any(d['decision_time_ms'] != event_clock(d['unit_index']) for d in decisions):
        raise RewardUnavailable('[Reward] b02 requires the native media-available decision clock')
    legal = [d for d in decisions if d['phase'] == 'window' and d['decision_time_ms'] >= ready]
    if not legal:
        raise RewardUnavailable('[Reward] No observed legal response decision')
    result.update(ready_ms=ready, ready_basis=basis, first_legal_unit=legal[0]['unit_index'])
    segments, current = [], []
    for d in decisions:
        current.append(d)
        if d['turn_eos']:
            segments.append(current)
            current = []
    if current:
        segments.append(current)
    candidate = None
    for segment in segments:
        body = [d for d in segment if d['text'].strip()]
        if body and body[0]['decision_time_ms'] >= start:
            candidate = segment, body[0]
            break
    if candidate is None:
        return dict(result, status='no_separable_new_answer')
    segment, onset = candidate
    # Native output can start a body with tts_bos (or text), without speak.
    # Observed early body speech is already premature; the sampled-speak
    # requirement below applies to awarding a legal onset, not to recognizing
    # an early answer. Never shift that onset to a later well-formed chunk.
    if onset['decision_time_ms'] < ready:
        return dict(result, status='premature_new_turn')
    speaks = [d for d in segment if SPEAK in d['token_ids']]
    if not speaks or SPEAK not in onset['token_ids']:
        error = RewardUnavailable('[Reward] Body output lacks the expected native speak token')
        error.onset_unit = onset['unit_index']
        raise error
    if speaks[0]['decision_time_ms'] < ready:
        return dict(result, status='premature_new_turn')
    if kind in ('semantic_pause', 'semantic_complete') and any(
            SPEAK in d['token_ids'] and start <= d['decision_time_ms'] < ready for d in decisions):
        return dict(result, status='premature_speak_during_utterance')
    if onset['phase'] != 'window':
        return dict(result, status='fixed_prefix_onset')
    waits = onset['unit_index'] - legal[0]['unit_index']
    if waits < 0:
        raise RewardUnavailable('[Reward] Onset precedes the legal decision')
    return dict(result, status='scored', score=1. / (1 + waits),
                onset_unit=onset['unit_index'], onset_ms=onset['decision_time_ms'],
                first_speak_token_ms=speaks[0]['decision_time_ms'],
                extra_wait_units=waits, latency_ms=onset['decision_time_ms'] - ready)


def validated_timing(sample):
    envelope = validated_context(sample)
    gt = envelope['ground_truth']
    timing = response_timing(envelope['trajectory'], gt['opportunities'][0], gt.get('evaluation'))
    if timing['status'] == 'scored':
        actions = [a for a in sample.actions if a['unit_index'] == timing['onset_unit']
                   and a.get('token_id') == SPEAK]
        if not any(a.get('loss_mask') and a.get('sampled') and not a.get('greedy')
                   and not a.get('prefix_replayed') for a in actions):
            raise RewardUnavailable('[Reward] Response onset must be an actual sampled window speak action')
    return timing


def evaluate(sample, *, interruption_judge=None, behavior_judge=None):
    timing = validated_timing(sample)
    base = evaluate_behavior(sample, interruption_judge=interruption_judge, behavior_judge=behavior_judge)
    reward = combine(base.reward, timing['score'])
    return RewardOutput(reward, dict(base.diagnostics, reward_contract=CONTRACT,
        behavior_reward=base.reward, behavior_contribution=BEHAVIOR_WEIGHT * base.reward, b02=reward, timing_score=timing['score'],
        timing_bonus=BONUS * base.reward * timing['score'], timing_status=timing['status'],
        timing_extra_wait_units=timing['extra_wait_units'], timing_latency_ms=timing['latency_ms'],
        timing=timing, formula='b*(0.7+0.3T); T=1/(1+extra_wait_units)',
        used_for_training='target_binary_gated_legal_speak_timing',
        content_quality_used_for_training=False))


def score(sample, http_config):
    """Live HTTP entry point; context identity includes policy version/contract."""
    envelope = validated_context(sample)
    gt = envelope['ground_truth']
    response_timing(envelope['trajectory'], gt['opportunities'][0], gt.get('evaluation'))
    context = deepcopy(sample.context)
    context['reward_contract'] = CONTRACT
    return submit(replace(sample, context=context), http_config)
