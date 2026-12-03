"""Repeat missing B800 onsets and scored controls using the prefill validation entry."""
import argparse
from collections import Counter, defaultdict
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile


MISSING = '[Reward] Body output lacks the expected native speak token'


def rows(path):
    with path.open(encoding='utf-8-sig') as stream:
        for line in stream:
            if line.strip():
                yield json.loads(line)


def diagnostics(row):
    d = row['diagnostics']
    return json.loads(d) if isinstance(d, str) else d


def event_key(gt):
    opportunity, = gt['opportunities']
    return gt['source']['uid'], opportunity['event_id'], gt['evaluation']['stratum']


def select_manifest(previous, manifest, output):
    failed, controls = [], defaultdict(list)
    for row in rows(previous):
        d = diagnostics(row)
        if d.get('scoring_failure_reason') == MISSING:
            failed.append(event_key(row['gts']))
        elif d.get('timing_status') == 'scored':
            key = event_key(row['gts'])
            controls[key[-1]].append(key)
    if not failed:
        raise ValueError('The supplied validation dump contains no missing native speak onsets')
    selected = list(failed)
    for stratum, count in Counter(key[-1] for key in failed).items():
        selected.extend(controls[stratum][:count])
    if len(set(selected)) != len(selected):
        raise ValueError('Repeated event identity in selected validation records')
    by_key = {}
    for event in rows(manifest):
        key = event_key(event['gt'])
        if key in selected:
            if key in by_key:
                raise ValueError(f'Ambiguous validation manifest event {key}')
            by_key[key] = event
    missing = set(selected) - by_key.keys()
    if missing:
        raise ValueError(f'Selected events missing from validation manifest: {missing}')
    original_status = {}
    with output.open('x', encoding='utf-8') as stream:
        for i, key in enumerate(selected):
            event = by_key[key]
            case = event['scheme01_input']['case']
            case['audio'] = str((manifest.parent / case['audio']).resolve())
            stream.write(json.dumps(event, ensure_ascii=False) + '\n')
            original_status[key] = 'missing_speak' if i < len(failed) else 'scored'
    return original_status


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('previous_dump', type=Path)
    parser.add_argument('--manifest', type=Path)
    args = parser.parse_args()
    project = Path(os.environ.get('PROJECT_ROOT') or Path(__file__).resolve().parents[2]).resolve()
    share = Path(os.environ.get('B800_SHARE_ROOT') or
                 '/opt/huawei/dataset/workspace_lyj_guiyang/0328/huanyu_rl_share_20261117')
    manifest = args.manifest or share / 'valid_prefill.jsonl'
    entry = project / 'verl_omni_ext/run_b800_context_prefill.sh'
    if not entry.is_file():
        entry = project / 'run_b800_context_prefill.sh'
    if not entry.is_file():
        parser.error(f'Cannot find run_b800_context_prefill.sh under {project}')
    runs = project / 'runs'
    runs.mkdir(exist_ok=True)
    run = Path(tempfile.mkdtemp(prefix='b800_prefill_onset_val_', dir=runs))
    subset = run / 'validation_subset.jsonl'
    selected = select_manifest(args.previous_dump, manifest, subset)
    print('Previous outcomes:', dict(Counter(selected.values())), 'Run:', run, flush=True)
    env = dict(os.environ, PROJECT_ROOT=str(project), PYTHON=sys.executable, HUANYU_RUN_DIR=str(run),
               EXPERIMENT_NAME=run.name, DEFAULT_LOCAL_DIR=str(run / 'checkpoints'),
               SCHEME01_VAL_FILE=str(subset), VAL_MAX_SAMPLES='-1', TRAIN_MAX_SAMPLES='-1',
               NNODES='1', NPUS_PER_NODE='16', NUM_NPUS='16', ROLLOUT_TP='4',
               TRAIN_BATCH_SIZE='8', PPO_MINI_BATCH_SIZE='8', ROLLOUT_N='8',
               ROLLOUT_MAX_NUM_SEQS='1024', DUPLEX_MAX_SESSIONS='1024',
               VAL_BEFORE_TRAIN='true', TOTAL_TRAINING_STEPS='1', RESUME_MODE='disable',
               TEST_FREQ='-1', SAVE_FREQ='-1', B800_PREFILL_ONSET_AUDIT='1')
    for key in ('ROLLOUT_CORR_DUMP_DIR', 'B800_PREFILL_TRACE_DIR', 'HUANYU_DUPLEX_LOGIT_DUMP_DIR'):
        env.pop(key, None)
    subprocess.run(['bash', str(entry), 'trainer.val_only=true', 'trainer.resume_from_path=null',
                    '++ray_kwargs.ray_init.runtime_env.env_vars.B800_PREFILL_ONSET_AUDIT="1"'],
                   cwd=project, env=env, check=True)
    result = run / 'validation_dump/0.jsonl'
    seen = set()
    for row in rows(result):
        key, d = event_key(row['gts']), diagnostics(row)
        if key in seen or key not in selected:
            raise ValueError(f'Unexpected or duplicate validation result: {key}')
        seen.add(key)
        status = d.get('scoring_failure_reason') or d.get('timing_status')
        probe = d.get('onset_audit')
        if status in (MISSING, 'scored') and not probe:
            raise ValueError(f'Missing worker onset audit for {key}; check deployed reward code')
        print(json.dumps(dict(event=key, previous=selected[key], current=status, audit=probe), ensure_ascii=False))
    if seen != selected.keys():
        raise ValueError(f'Missing validation results: {selected.keys() - seen}')
    print('Validation dump:', result)


if __name__ == '__main__':
    main()
