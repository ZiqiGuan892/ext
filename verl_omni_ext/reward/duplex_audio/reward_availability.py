"""Explicit missing-score state, independent of a legitimate zero reward."""
from collections import Counter


class ScoringUnavailable(RuntimeError):
    def __init__(self, reason, *, request_id=None):
        super().__init__('Scoring unavailable: ' + reason)
        self.reason = reason
        self.request_id = request_id


class ScoringTimeout(ScoringUnavailable, TimeoutError):
    pass


def missing_diagnostics(sample, error):
    envelope = sample.context.get('scheme01', {})
    trajectory = envelope.get('trajectory', {})
    opportunities = envelope.get('ground_truth', {}).get('opportunities', [])
    return dict(reward_available=False, actual_reward=None, score_status='unavailable',
        scoring_failure_reason=error.reason, http_request_id=error.request_id,
        kind=opportunities[0]['kind'] if len(opportunities) == 1 else None,
        stop_reason=trajectory.get('stop_reason'), used_for_training='masked_missing_reward')


def availability(extra):
    diagnostic = extra.get('reward_extra_info', {}).get('diagnostics', {})
    flag = diagnostic.get('reward_available', True)
    if type(flag) is not bool:
        raise ValueError('[Reward] Invalid reward availability flag')
    if not flag and (diagnostic.get('score_status') != 'unavailable'
                     or diagnostic.get('actual_reward') is not None
                     or not diagnostic.get('scoring_failure_reason')):
        raise ValueError('[Reward] Missing score lacks explicit failure receipt')
    return flag


def mask_plan(keys, tags, extras, *, expected_size, max_missing_per_group, max_missing_fraction):
    if not 0 <= max_missing_per_group <= expected_size - 2 or not 0 <= max_missing_fraction < 1:
        raise ValueError('[Reward] Invalid missing-score budget')
    if not len(keys) == len(tags) == len(extras):
        raise ValueError('[Reward] Missing-score metadata length mismatch')
    total, missing = Counter(), Counter()
    valid, masked, padding = [], [], []
    for i, (key, tag, extra) in enumerate(zip(keys, tags, extras)):
        if tag.get('is_padding', False):
            padding.append(i)
            continue
        uid = key.rsplit('_', 2)[0]
        total[uid] += 1
        if availability(extra): valid.append(i)
        else:
            missing[uid] += 1
            masked.append(i)
    if not total or any(n != expected_size for n in total.values()):
        raise ValueError('[Reward] Missing-score masking cannot repair incomplete generation groups')
    if any(n > max_missing_per_group for n in missing.values()):
        raise ScoringUnavailable('[Reward] group_missing_score_budget_exceeded')
    if len(masked) / sum(total.values()) > max_missing_fraction:
        raise ScoringUnavailable('[Reward] batch_missing_score_budget_exceeded')
    return dict(valid=valid, masked=masked, padding=padding, valid_count=len(valid),
        metrics={'scheme01/missing_reward_count': len(masked),
                 'scheme01/missing_reward_fraction': len(masked)/sum(total.values()),
                 'scheme01/groups_with_missing_reward': len(missing),
                 'scheme01/fully_scored_groups': len(total)-len(missing),
                 'scheme01/effective_group_size_min': min(n-missing[u] for u,n in total.items()),
                 'scheme01/effective_group_size_mean': len(valid)/len(total),
                 'scheme01/loss_denominator_trajectories': len(valid)})
