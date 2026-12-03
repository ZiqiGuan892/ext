import asyncio
import importlib
import json
from pathlib import Path
import sys
from types import ModuleType, SimpleNamespace
from unittest.mock import patch

import pytest

ROOT = Path(__file__).resolve().parents[2]
EXT = ROOT / 'verl_omni_ext_duplex_py_sh'
if not EXT.is_dir():
    EXT = ROOT / 'verl_omni_ext'


@pytest.fixture
def modules():
    with patch.dict(sys.modules):
        for name in list(sys.modules):
            if name == 'verl_omni_ext' or name.startswith('verl_omni_ext.'):
                del sys.modules[name]
        for part in ('', '.reward', '.tools'):
            name = 'verl_omni_ext' + part
            pkg = sys.modules[name] = ModuleType(name)
            pkg.__path__ = [str(EXT / part.strip('.'))]
        sys.modules['verl'] = SimpleNamespace(DataProto=object)
        registry = 'verl.experimental.reward_loop.reward_manager'
        sys.modules[registry + '.registry'] = SimpleNamespace(register=lambda _: lambda cls: cls)
        sys.modules[registry + '.base'] = SimpleNamespace(RewardManagerBase=object)
        yield (importlib.import_module('verl_omni_ext.reward.managers'),
               importlib.import_module('verl_omni_ext.reward.duplex_audio.scheme01_b02'),
               importlib.import_module('verl_omni_ext.tools.replay_b800_prefill_onset'))


@pytest.mark.parametrize('scenario,enabled', [('missing', True), ('missing', False),
                                              ('scored', True), ('no_actions', True)])
def test_validation_receipt(modules, monkeypatch, scenario, enabled):
    managers, b02, _ = modules
    monkeypatch.setenv('B800_PREFILL_ONSET_AUDIT', str(int(enabled)))
    identity = dict(sample_id='event', group_size=1, member=0, policy_version=0)
    gt = dict(opportunities=[dict(kind='interruption', event_id='event', start_ms=1200, end_ms=2400)],
              evaluation=dict(schema='scheme01_validation_v1', stratum='deny', source='humandial'))
    decisions, events, actions = [], [], []
    for i, ids in enumerate(([248088], [248088], [40, 248096] if scenario == 'missing' else [248089, 40, 248096])):
        decision = dict(unit_index=i, token_ids=ids, phase='prefix' if i == 0 else 'window',
                        decision_time_ms=b02.event_clock(i), kind='listen' if i < 2 else 'speak_done',
                        text='reply' if i == 2 else '', turn_eos=i == 2)
        decisions.append(decision)
        events.append(dict(decision, audit=dict(unit_index=i, forced=i == 0, input_token_ids=[71, 248089])))
        for step, token in enumerate(ids):
            sampled = i > 0 and scenario != 'no_actions'
            actions.append(dict(unit_index=i, step=step, token_id=token, loss_mask=sampled, sampled=sampled, greedy=False))
    traj = dict(view='single_event', stop_reason='turn_eos', window_contract='target_event_turn_eos_u2o_state_v4',
                observation_complete=True, observation_end_ms=b02.event_clock(2), decisions=decisions)
    envelope = dict(schema='huanyu_scheme01_live_v2', identity=identity, target_event_id='event',
                    shared_prefix_units=1, stop_unit=2, ground_truth=gt, trajectory=traj)
    meta = dict(identity, scheme01=envelope, episode_offset_ms=0, prefix_input_units=1,
                shared_prefix_units=1, events=events, actions=actions)
    data = SimpleNamespace(meta_info={'reply_meta': [meta]}, non_tensor_batch={'_validate': [True]})
    calls = []
    def submit(sample, config):
        calls.append(sample)
        timing = b02.validated_timing(sample)
        return b02.RewardOutput(.75, dict(timing_status=timing['status'], timing=timing))
    monkeypatch.setattr(b02, 'submit', submit)
    manager = object.__new__(managers.DuplexAudioRewardManager)
    manager.missing_reward_mask, manager.score_http_config, manager.compute_score = True, {}, b02.score
    result = asyncio.run(manager.run_single(data))
    d = json.loads(result['reward_extra_info']['diagnostics'])
    assert bool(calls) == (scenario == 'scored')
    assert result['reward_score'] == (.75 if scenario == 'scored' else 0)
    if scenario != 'scored':
        assert d['reward_available'] is False
    if not enabled:
        assert 'onset_audit' not in d
        return
    probe = d['onset_audit']
    if scenario == 'no_actions':
        assert probe['window_loss_tokens'] == 0 and probe['onset_unit'] is None
    else:
        assert probe['onset_unit'] == 2
        prev, onset = probe['units']
        assert prev['emitted_ids'] == [248088]
        assert onset['emitted_ids'] == decisions[2]['token_ids']
        assert onset['input_tail'][-1] == 248089
        assert onset['loss_mask'] == [True] * len(onset['emitted_ids'])


def test_selected_events_are_joined_by_ground_truth(modules, tmp_path):
    _, _, replay = modules
    manifest, previous, output = [tmp_path / n for n in ('valid.jsonl', '0.jsonl', 'subset.jsonl')]
    def event(i, stratum):
        gt = dict(source={'uid': 'parent'}, opportunities=[{'event_id': str(i)}], evaluation={'stratum': stratum})
        return dict(id=str(i), gt=gt, scheme01_input={'case': {'audio': 'media/test.wav'}})
    events = [event(1, 'deny'), event(2, 'wait'), event(3, 'deny')]
    manifest.write_text('\n'.join(map(json.dumps, events)))
    previous.write_text('\n'.join(json.dumps(dict(uid='runtime-uuid', gts=e['gt'], diagnostics=json.dumps(d)))
                        for e, d in zip(reversed(events), [{'scoring_failure_reason': replay.MISSING},
                                                       {'timing_status': 'scored'}, {'timing_status': 'scored'}])))
    chosen = replay.select_manifest(previous, manifest, output)
    assert list(chosen.values()) == ['missing_speak', 'scored']
    assert [e['id'] for e in replay.rows(output)] == ['3', '1']
    assert all(Path(e['scheme01_input']['case']['audio']) == tmp_path / 'media/test.wav' for e in replay.rows(output))


def test_replay_entry_runs_only_validation(modules, tmp_path, monkeypatch, capsys):
    _, _, replay = modules
    project = tmp_path / 'project'
    project.mkdir()
    entry = project / 'run_b800_context_prefill.sh'
    entry.touch()
    gt = dict(source={'uid': 'parent'}, opportunities=[{'event_id': 'x'}], evaluation={'stratum': 'ask'})
    manifest, previous = tmp_path / 'valid_prefill.jsonl', tmp_path / '0.jsonl'
    manifest.write_text(json.dumps(dict(gt=gt, scheme01_input={'case': {'audio': 'audio.wav'}})))
    previous.write_text(json.dumps(dict(gts=gt, diagnostics={'scoring_failure_reason': replay.MISSING})))
    monkeypatch.setenv('PROJECT_ROOT', str(project))
    monkeypatch.setenv('ROLLOUT_CORR_DUMP_DIR', 'old')
    monkeypatch.setattr(sys, 'argv', ['replay', str(previous), '--manifest', str(manifest)])

    def validate(cmd, cwd, env, check):
        assert cwd == project and check and cmd[:2] == ['bash', str(entry)]
        assert 'trainer.val_only=true' in cmd and env['VAL_BEFORE_TRAIN'] == 'true'
        assert '++ray_kwargs.ray_init.runtime_env.env_vars.B800_PREFILL_ONSET_AUDIT="1"' in cmd
        assert env['NNODES'] == '1' and env['NUM_NPUS'] == '16' and 'ROLLOUT_CORR_DUMP_DIR' not in env
        assert list(replay.rows(Path(env['SCHEME01_VAL_FILE'])))[0]['gt'] == gt
        dump = Path(env['HUANYU_RUN_DIR']) / 'validation_dump'
        dump.mkdir()
        # A new sampled trajectory may pass the check that previously failed.
        (dump / '0.jsonl').write_text(json.dumps(dict(gts=gt, diagnostics=dict(
            timing_status='scored', onset_audit={'onset_unit': 3}))))

    monkeypatch.setattr(replay.subprocess, 'run', validate)
    replay.main()
    assert '"previous": "missing_speak", "current": "scored"' in capsys.readouterr().out
