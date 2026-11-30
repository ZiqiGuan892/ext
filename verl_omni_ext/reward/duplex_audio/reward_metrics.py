"""Finite, denominator-explicit reward metrics shared by train and validation."""
from collections import defaultdict
import math

FIELDS = {'b':'behavior_reward','B1':'B1','Q':'quality_normalized',
          'correctness':'correctness_normalized','length_score':'length_score','body_tokens':'body_tokens',
          'C':'C','quality_bonus':'quality_bonus','b02':'b02','behavior_contribution':'behavior_contribution','T':'timing_score','timing_bonus':'timing_bonus',
          'extra_wait_units':'timing_extra_wait_units','response_latency_ms':'timing_latency_ms'}


TIMING_STATUSES = ('scored', 'not_applicable_no_new_reply', 'no_separable_new_answer',
                   'premature_new_turn', 'premature_speak_during_utterance', 'fixed_prefix_onset')

def summarize(rows, namespace):
    """rows contain actual_reward, diagnostics, source/stratum; never padding."""
    buckets = defaultdict(list)
    for row in rows:
        if row.get('is_padding'):
            continue
        buckets['all'].append(row)
        for dimension in ('source','stratum'):
            if row.get(dimension):
                buckets[dimension+'/'+str(row[dimension])].append(row)
    metrics = {}
    for bucket, values in buckets.items():
        prefix = namespace + '/reward' + ('' if bucket=='all' else '/'+bucket)
        n = len(values)
        metrics[prefix+'/count'] = n
        for name, key in {'actual':'actual_reward', **FIELDS}.items():
            observed = [v.get(key) if name=='actual' else v.get('diagnostics',{}).get(key) for v in values]
            finite = [float(v) for v in observed if type(v) in (int,float) and math.isfinite(v)]
            metrics[prefix+'/'+name+'/count'] = len(finite)
            metrics[prefix+'/'+name+'/coverage'] = len(finite)/n
            if finite:
                metrics[prefix+'/'+name+'/mean'] = sum(finite)/len(finite)
                metrics[prefix+'/'+name+'/min'] = min(finite)
                metrics[prefix+'/'+name+'/max'] = max(finite)
                if name in ('extra_wait_units', 'response_latency_ms'):
                    ordered = sorted(finite)
                    for quantile in (50, 90, 95):
                        # Nearest-rank quantiles, with the same finite-only denominator.
                        metrics[prefix+'/'+name+'/p'+str(quantile)] = ordered[math.ceil(len(ordered)*quantile/100)-1]
        timing_rows = [v for v in values if v.get('diagnostics',{}).get('timing_status') is not None]
        if timing_rows:
            metrics[prefix+'/timing_status/count'] = len(timing_rows)
            metrics[prefix+'/timing_status/coverage'] = len(timing_rows)/n
            for status in TIMING_STATUSES:
                count = sum(v['diagnostics']['timing_status']==status for v in timing_rows)
                metrics[prefix+'/timing_status/'+status+'/count'] = count
                metrics[prefix+'/timing_status/'+status+'/fraction'] = count/len(timing_rows)
        for status in ('scored','not_applicable','not_needed_behavior_zero','unavailable'):
            metrics[prefix+'/quality_status/'+status] = sum(v.get('diagnostics',{}).get('quality_status')==status for v in values)/n
        metrics[prefix+'/missing_reward_fraction'] = sum(v.get('actual_reward') is None for v in values)/n
        metrics[prefix+'/truncated_fraction'] = sum(v.get('diagnostics',{}).get('stop_reason')=='tail_limit' for v in values)/n
    return metrics
