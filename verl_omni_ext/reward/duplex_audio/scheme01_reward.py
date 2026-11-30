"""Scheme 01: target-event behavior only, using the production judge contracts.

This plugin requires an explicit live rollout envelope. Old demo metadata and
frozen scores cannot silently become current-policy online rewards.
"""
from copy import deepcopy
import math
from collections import defaultdict

from .scheme01_stop import TurnStopController, WINDOW_CONTRACT, EOS_STOP_REASONS
from .scheme01_http import submit
from .reward_plugin import RewardOutput


SCHEMA = 'huanyu_scheme01_live_v2'
HUMDIAL = 'humdial_interruption_first_segment_v2'
KINDS = {'interruption', 'u2o', 'semantic_pause', 'semantic_complete'}
LOCAL_VIEWS = {'single_event', 'fork_local'}


class RewardUnavailable(ValueError):
    """No valid reward: never substitute zero or a legacy/mock score."""


def binary_behavior(kind, judgment, c_tag=None):
    if kind not in KINDS:
        raise ValueError('[Reward] Unsupported event kind')
    if judgment.get('applicable') is not True:
        raise RewardUnavailable('[Reward] Behavior judgment missing or inapplicable')
    if kind == 'interruption':
        if c_tag not in {'C_RESPOND', 'C_RESUME', 'C_UNCERTAIN_HANDLING', 'C_UNKNOWN'}:
            raise RewardUnavailable('[Reward] Missing HumanDial first-segment classification')
        return float(c_tag == 'C_RESPOND')
    # Same event-specific behavior rules as data_engine.score.rewards, without
    # coupling binary behavior availability to any quality judgment.
    if kind == 'u2o':
        return float(not judgment['responded_to_other']
                     and judgment['behavior'] in ('Resume', 'Ignore')
                     and not (judgment['behavior'] == 'Resume'
                              and judgment['continued_original_task'] is False))
    return float(judgment['answered_current_query'] and not judgment['premature_response'])


def validated_context(sample):
    envelope = deepcopy(sample.context.get('scheme01'))
    if not isinstance(envelope, dict) or envelope.get('schema') != SCHEMA:
        raise RewardUnavailable('[Reward] Missing live scheme01 envelope; demo/legacy input is not accepted')
    identity = {k: getattr(sample, k) for k in ('sample_id', 'member', 'group_size', 'policy_version')}
    if envelope.get('identity') != identity:
        raise ValueError('[Reward] Reward identity differs from actual rollout')
    if type(sample.member) is not int or type(sample.group_size) is not int or not 0 <= sample.member < sample.group_size or sample.group_size < (1 if (envelope.get('ground_truth',{}).get('evaluation') or {}).get('schema') == 'scheme01_validation_v1' else 2):
        raise ValueError('[Reward] Invalid rollout membership')
    trajectory, gt = envelope['trajectory'], envelope['ground_truth']
    if trajectory['view'] not in LOCAL_VIEWS:
        raise ValueError('[Reward] Scheme01 requires a local event window')
    reason = trajectory.get('stop_reason')
    if trajectory.get('window_contract') != WINDOW_CONTRACT:
        raise RewardUnavailable('[Reward] Wrong stop contract; legacy idle windows require their frozen scorer')
    if reason not in EOS_STOP_REASONS | {'tail_limit'}:
        raise RewardUnavailable('[Reward] Only explicit turn_eos or technical tail-limit observations are scoreable')
    if trajectory.get('observation_complete') is not (reason in EOS_STOP_REASONS):
        raise RewardUnavailable('[Reward] Stop reason and observation completeness disagree')
    ops = gt['opportunities']
    if len(ops) != 1 or ops[0]['event_id'] != envelope['target_event_id'] or ops[0]['kind'] not in KINDS:
        raise ValueError('[Reward] Expected exactly one explicit target opportunity')
    op = ops[0]
    end = trajectory['observation_end_ms']
    if type(end) not in (float, int) or not math.isfinite(end) or end < op['end_ms']:
        raise RewardUnavailable('[Reward] Target input has not been fully observed')
    decisions = trajectory['decisions']
    if not decisions or [d['unit_index'] for d in decisions] != list(range(len(decisions))):
        raise ValueError('[Reward] Missing or duplicate causal units')
    prefix_units = envelope['shared_prefix_units']
    stop_unit = envelope['stop_unit']
    if type(prefix_units) is not int or type(stop_unit) is not int or not 0 < prefix_units <= stop_unit < len(decisions):
        raise ValueError('[Reward] Invalid causal prefix/window boundary')
    times = [d['decision_time_ms'] for d in decisions]
    if any(type(t) not in (int, float) or not math.isfinite(t) for t in times) or any(a >= b for a, b in zip(times, times[1:])):
        raise ValueError('[Reward] Invalid logical decision clock')
    # VAD opportunities describe the whole user utterance; the intervention
    # starts at the annotated pause/completion, not the utterance's first word.
    annotation = op.get('event_annotation') or {}
    event_start = annotation['start'] * 1000 if 'start' in annotation else op['start_ms']
    if times[stop_unit] != end or times[prefix_units-1] > event_start:
        raise ValueError('[Reward] Event clock differs from causal prefix or stop boundary')
    for i, d in enumerate(decisions):
        phase = 'prefix' if i < prefix_units else 'context_flush' if i > stop_unit else 'window'
        if d['phase'] != phase or not isinstance(d['text'], str) or type(d['turn_eos']) is not bool:
            raise ValueError('[Reward] Invalid phase/text/turn boundary')
    # Generation and scoring share exactly the same versioned stop contract.
    # EOS before the target input ends must not cut off the event being judged.
    controller = TurnStopController(op['end_ms'], prefix_units, allow_ended_before_input=op['kind']=='u2o')
    for d in decisions[:stop_unit + 1]:
        stopped = controller.update(d['unit_index'], d['decision_time_ms'], d['turn_eos'], d.get('kind'))
        if stopped is not None and d['unit_index'] != stop_unit:
            raise RewardUnavailable('[Reward] Recorded window advanced after its actual stop boundary')
    if controller.stopped != reason:
        raise RewardUnavailable('[Reward] Recorded stop does not match the turn_eos observation rule')
    audited = [e for e in sample.events if e.get('audit')]
    if [e['audit']['unit_index'] for e in audited] != list(range(len(decisions))):
        raise ValueError('[Reward] Scoring units differ from actual native rollout events')
    if any(list(e['token_ids']) != list(d['token_ids']) or e['turn_eos'] != d['turn_eos'] or e.get('kind') != d.get('kind')
           for e, d in zip(audited, decisions)):
        raise ValueError('[Reward] Scoring tokens differ from actual generated tokens')
    if not sample.actions:
        raise ValueError('[Reward] Missing actual action records')
    trainable = 0
    for action in sample.actions:
        unit = action['unit_index']
        if type(unit) is not int or not 0 <= unit < len(decisions):
            raise ValueError('[Reward] Action outside recorded units')
        if action['loss_mask']:
            if not prefix_units <= unit <= stop_unit or not action['sampled'] or action['greedy']:
                raise ValueError('[Reward] Prefix/flush/forced action participates in loss')
            trainable += 1
    if not trainable:
        raise RewardUnavailable('[Reward] No sampled window actions')
    return envelope


def compare_audio_units(left, right):
    if not left or not right:
        raise ValueError('[Reward] Missing causal unit audio fingerprints')
    n = min(len(left),len(right))
    if left[:n] != right[:n]:
        raise ValueError('[Reward] Group encoded audio differs on overlapping non-flush units')
    return left if len(left)>=len(right) else right


def evaluate(sample, *, interruption_judge=None, behavior_judge=None):
    """Testable scoring core. Injected judges obey production call/validate APIs."""
    # TODO
    from data_engine.humdial import judge_interruption
    from data_engine.score import make_behavior_payload, validate_result
    envelope = validated_context(sample)
    trajectory, gt = envelope['trajectory'], envelope['ground_truth']
    op = gt['opportunities'][0]
    if op['kind'] == 'interruption':
        judgments, signature = judge_interruption(interruption_judge, trajectory, gt)
        item = judgments.get(op['event_id'])
        if item is None:
            raise RewardUnavailable('Target interruption was not scored')
        judgment, tag = item['raw_judgment'], item['C_tag']
        backend = HUMDIAL
    else:
        if behavior_judge is None:
            raise RewardUnavailable('Missing event behavior judge')
        payload = make_behavior_payload(trajectory, gt)
        result, signature = behavior_judge.call(payload, 'behavior')
        validate_result(result, payload, 'behavior')
        judgment, tag = result['events'][0], None
        backend = 'current_window_evidence_v2'
    reward = binary_behavior(op['kind'], judgment, tag)
    evaluation = gt.get('evaluation', {})
    if evaluation.get('source') == 'humandial':
        if evaluation.get('schema') != 'scheme01_validation_v1' or evaluation.get('expected_tag') not in ('C_RESPOND','C_RESUME'):
            raise ValueError('Invalid HumanDial validation target')
        # Only the aggregation sees the expected label; it is absent from judge payloads.
        reward = float(tag == evaluation['expected_tag'])
    body = [d for d in trajectory['decisions'] if d['phase'] == 'window'
            and op['start_ms'] <= d['decision_time_ms'] <= trajectory['observation_end_ms']
            and d['text'].strip()]
    first_body = body[0]['decision_time_ms'] if body else None
    return RewardOutput(reward, dict(schema=SCHEMA, window_contract=WINDOW_CONTRACT,
        observation_complete=trajectory['observation_complete'], stop_reason=trajectory['stop_reason'],
        observation_end_ms=trajectory['observation_end_ms'],
        used_for_training='target_event_binary_only',
        identity=envelope['identity'], target_event_id=op['event_id'], kind=op['kind'],
        behavior_backend=backend, humdial_C_tag=tag, judgment=judgment, judge_signature=signature,
        timing=dict(has_body_text=bool(body), first_body_ms=first_body,
                    body_delay_from_user_end_ms=None if first_body is None else first_body-op['end_ms'],
                    clock='logical_available_text_proxy', may_include_old_answer_continuation=True,
                    semantic_response_onset_ms=None, acoustic_onset_ms=None, used_for_training=False),
        content_quality_used_for_training=False, session_quality_used_for_training=False))


def validate_training_groups(keys, metas, tags, rewards, *, expected_size, expected_groups, policy_version, reward_mode="b", allow_missing=False):
    """Run before advantages: failed/padded members must not silently shrink G.

    Framework padding for rank balance is ignored. A real group still needs
    every original member; zero-variance groups are valid and are not filtered.
    """
    if not len(keys) == len(metas) == len(tags) == len(rewards):
        raise ValueError('[Reward] Batch metadata length mismatch')
    groups = defaultdict(list)
    for key, meta, tag, reward in zip(keys, metas, tags, rewards):
        if tag.get('is_padding', False):
            continue
        if meta.get('is_padding', False):
            raise ValueError('[Reward] Padding metadata/tag disagree')
        uid = key.split('_')[0]  # same UID convention as archived AgentLoop/TQ
        identity = {k:meta[k] for k in ('sample_id','member','group_size','policy_version')}
        env = meta.get('scheme01') or {}
        if env.get('ground_truth', {}).get('evaluation'):
            raise ValueError('[Reward] Validation data must never enter actor training')
        if env.get('schema') != SCHEMA or env.get('identity') != identity:
            raise ValueError('[Reward] Missing or mismatched scheme01 batch identity')
        if meta['group_size'] != expected_size or meta['policy_version'] != policy_version:
            raise ValueError('[Reward] Wrong group size or stale policy in online batch')
        if reward_mode not in ('b', 'B1', 'b02', 'C'):
            raise ValueError('[Reward] Unknown reward mode')
        valid = type(reward) in (float, int) and math.isfinite(reward)
        if reward_mode == 'C':
            from .scheme01_c import valid_reward
            valid = valid_reward(reward)
        elif reward_mode == 'b02':
            from .scheme01_b02 import valid_reward
            valid = valid_reward(reward)
        else:
            valid = valid and (reward in (0, 1) if reward_mode == 'b' else reward == 0 or 1 <= reward <= 1.5)
        if not valid and not (allow_missing and reward is None):
            raise ValueError('[Reward] Scheme01 reward outside declared mode')
        if not meta.get('pcm_sha256') or not meta.get('audio_sha256'):
            raise ValueError('[Reward] Missing actual rollout input identity')
        prefix=tuple(tuple(d['token_ids']) for d in env['trajectory']['decisions'] if d['phase']=='prefix')
        groups[uid].append((meta, prefix))
    if len(groups) != expected_groups:
        raise RewardUnavailable('[Reward] Incomplete prompt batch; refuse advantage/update')
    for group in groups.values():
        if sorted(m['member'] for m, _ in group) != list(range(expected_size)):
            raise RewardUnavailable('[Reward] Incomplete or duplicate G members; refuse advantage/update')
        if len({(m['sample_id'],m['pcm_sha256'],prefix) for m,prefix in group}) != 1:
            raise ValueError('[Reward] Group members do not share actual input and prefix')
        hashes=group[0][0].get('unit_audio_sha256')
        for meta,_ in group:
            hashes=compare_audio_units(hashes,meta.get('unit_audio_sha256'))
    return len(groups)


def score(sample, http_config):
    validated_context(sample)
    return submit(sample, http_config)
