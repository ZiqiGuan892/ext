"""Launch only the explicitly frozen real-reward G8 validation recipe."""
import json
import os
from pathlib import Path
import sys
import time


def arguments(recipe, code, run, address, nodes):
    if recipe.get('full_selected_data') or recipe.get('debug_selected_data'):
        return full_arguments(recipe, code, run, address, nodes)
    if (recipe.get('scheme01') is not True or recipe.get('actor_backend')!='verl_sft_model'
            or recipe.get('group_size')!=8 or recipe.get('train_batch_size')!=8
            or recipe.get('mini_batch_size')!=8 or recipe.get('ppo_epochs')!=1
            or recipe.get('resume_from') or recipe.get('model_forward_gather_wait') is not True
            or nodes!=4 or not 1<=recipe['steps']<=5):
        raise ValueError('Expected frozen fresh-SFT FP32/wait-only G8 recipe on owned64')
    return ['--checkpoint','/opt/huawei/dataset/qwen35_ckpt_lyj_guiyang/omni/sft_1021_stage1/2000',
        '--demo',str(code/'scheme01-inputs/train.jsonl'),'--framework-flow','--actor-backend','verl_sft_model',
        '--activation-recompute','--train-batch-size','8','--mini-batch-size','8','--ppo-epochs','1',
        '--output',str(run/'training'),'--steps',str(recipe['steps']),'--save-freq',str(recipe['steps']),
        '--max-checkpoints','1','--train-scope','llm','--nodes','4','--devices-per-node','16',
        '--group-size','8','--cases','8','--rollout-tp','4','--rollout-memory','.5',
        '--max-model-len','8192','--lr','1e-6','--ray-address',address,
        '--reward','huanyu_duplex.scheme01_reward:score','--rollout-rs','seq_max_k2',
        '--rollout-rs-threshold','2.5','--weight-sync-shm-steps','1','--weight-sync-audit-steps','0','1']


def full_arguments(recipe, code, run, address, nodes):
    from huanyu_duplex.scheme01_schedule import epoch_steps
    mode = recipe['reward_mode']
    debug = recipe.get('debug_selected_data', False)
    from huanyu_duplex.scheme01_resume import resume_step
    restored_step = resume_step(recipe, run)
    restore_only = bool(recipe.get('resume_validation_only'))
    if debug and (recipe.get('full_selected_data') or mode not in ('b','b02','C')):
        raise ValueError('Debug smoke must be a separate b run')
    rows = 32 if debug else {'b':800, 'B1':1911, 'b02':800, 'C':1911}.get(mode)
    epochs = 1 if debug else 3
    samples = 10 if debug or restore_only else 100
    if (rows is None or recipe['input_rows'] != rows or recipe['epochs'] != epochs
            or recipe['train_batch_size'] != 32 or recipe['mini_batch_size'] != 32
            or recipe['group_size'] != 8 or recipe['ppo_epochs'] != 1
            or nodes != recipe.get('nodes',4) or nodes not in ((4,8) if mode in ('b02','C') else (4,))
            or recipe['lr'] != 2e-6 or recipe['warmup_steps'] != 3
            or recipe['actor_backend'] != 'verl_sft_model'
            or recipe.get('model_forward_gather_wait') is not True
            or recipe['steps'] != epochs * epoch_steps(rows, 32)
            or recipe.get('validation_samples') != samples or recipe.get('validation_frequency') != 5
            or recipe.get('validation_debug_samples', 0) != (10 if debug or restore_only else 0)):
        raise ValueError('Full selected-data recipe differs from authorized fresh G8/GBS32/3epoch plan')
    if mode in ('b02','C') and (recipe.get('lr_scheduler_type') != 'cosine' or recipe.get('min_lr_ratio') != .1):
        raise ValueError('b02 requires cosine decay to 2e-7 after warmup')
    plugin = {'B1':'huanyu_duplex.scheme01_b1:score','b':'huanyu_duplex.scheme01_b1:score_behavior','b02':'huanyu_duplex.scheme01_b02:score','C':'huanyu_duplex.scheme01_c:score'}[mode]
    return ['--checkpoint','/opt/huawei/dataset/qwen35_ckpt_lyj_guiyang/omni/sft_1021_stage1/2000',
        '--demo',str(code/'scheme01-inputs/train.jsonl'),'--framework-flow','--actor-backend','verl_sft_model',
        '--activation-recompute','--train-batch-size','32','--mini-batch-size','32','--ppo-epochs','1',
        '--epochs',str(epochs),'--warmup-steps','3','--keep-tail-batch',
        '--validation-manifest',str(code/'scheme01-inputs/valid.jsonl'),'--validation-frequency','5',
        '--validation-debug-samples',str(10 if debug or restore_only else 0),
        '--output',str(run/'training'),'--steps',str(recipe['steps']),
        '--save-freq',str(recipe['save_freq']),'--max-checkpoints','2','--train-scope','llm',
        '--nodes',str(nodes),'--devices-per-node','16','--group-size','8','--cases',str(rows),
        '--rollout-tp','4','--rollout-memory','.5','--max-model-len','8192','--lr','2e-6',
        '--lr-scheduler-type',recipe.get('lr_scheduler_type','constant'),
        '--min-lr-ratio',str(recipe.get('min_lr_ratio',0.0)),
        '--ray-address',address,'--reward',plugin,'--rollout-rs','seq_max_k2',
        '--rollout-rs-threshold','2.5','--weight-sync-shm-steps','1','--weight-sync-audit-steps','0','1','--wandb',
        '--project-name','huanyu-duplex-gspo',
        '--experiment-name',f"{'debug-' if debug else 'restore-check-' if restore_only else ''}{mode}-G8-gbs32-lr2e-6-ep{epochs}-wu3-{run.name}"] + missing_reward_arguments(recipe) + (['--resume-from',recipe['resume_from']] if restored_step else []) + (['--validate-only'] if restore_only else [])


def missing_reward_arguments(recipe):
    if not recipe.get('missing_reward_mask'): return []
    if (recipe['reward_mode'] not in ('b02','C') or recipe.get('max_missing_rewards_per_group') != 2
            or recipe.get('max_missing_reward_fraction') != .05):
        raise ValueError('Missing reward budget differs from authorization')
    args=['--missing-reward-mask','--max-missing-rewards-per-group','2',
          '--max-missing-reward-fraction','.05']
    if recipe.get('debug_missing_reward_sample'):
        if not recipe.get('debug_selected_data') or recipe['steps'] != 1:
            raise ValueError('No scoring fault injection in formal training')
        args += ['--debug-missing-reward-sample',recipe['debug_missing_reward_sample']]
    return args


def configure_score_transport(recipe):
    if recipe.get('score_http_config'):
        from huanyu_duplex.scheme01_http import rpc
        http=Path(recipe['score_http_config'])
        config=json.loads(http.read_text())
        token=Path(config['token_file']).read_text().strip()
        code_status,status=rpc(config['url'],token,'/health')
        probe=json.loads(Path(recipe['score_http_preflight']).read_text())
        if (code_status!=200 or status.get('status')!='running'
                or config['run_id']!=recipe['score_run_id'] or status.get('run_id')!=config['run_id']
                or probe.get('status')!='passed' or probe.get('run_id')!=config['run_id']
                or probe.get('real_external_judge') is not True
                or probe.get('cloud_nodes_passed')!=recipe.get('nodes',4)):
            raise ValueError('HTTP scoring requires a live matching service and matching-node real-judge preflight')
        if recipe.get('full_selected_data') or recipe.get('debug_selected_data'):
            from huanyu_duplex.scheme01_b1 import BEHAVIOR_CONTRACT
            if recipe.get('reward_mode') == 'b02':
                from huanyu_duplex.scheme01_b02 import CONTRACT as BEHAVIOR_CONTRACT
            if recipe.get('reward_mode') == 'C':
                from huanyu_duplex.scheme01_c import CONTRACT as BEHAVIOR_CONTRACT
            acceptance=json.loads(Path(recipe['diagnostics_preflight']).read_text())
            if acceptance.get('status')!='passed' or acceptance.get('reward_contract')!=BEHAVIOR_CONTRACT or acceptance.get('run_id')!=config['run_id']:
                raise ValueError('Reward component transport has not passed real scoring')
        if recipe.get('reward_mode') == 'B1':
            from huanyu_duplex.scheme01_b1 import CONTRACT
            acceptance=json.loads(Path(recipe['b1_preflight']).read_text())
            if acceptance.get('status')!='passed' or acceptance.get('reward_contract')!=CONTRACT or acceptance.get('run_id')!=config['run_id']:
                raise ValueError('B1 reward version has not passed real scoring')
        os.environ.pop('HUANYU_SCHEME01_SCORE_QUEUE',None)
        os.environ['HUANYU_SCHEME01_SCORE_HTTP_CONFIG']=str(http)
    else:
        queue=Path(recipe['score_queue'])
        if (queue/'STOP').exists():raise ValueError('Scoring bridge is stopped')
        config=json.loads((queue/'config.json').read_text())
        status=json.loads((queue/'status.json').read_text());probe=json.loads((queue/'preflight.json').read_text())
        if (config['run_id']!=recipe['score_run_id'] or status.get('run_id')!=config['run_id']
                or status.get('status')!='running' or not 0<=time.time()-status['at']<120
                or probe.get('status')!='passed' or probe.get('run_id')!=config['run_id']
                or probe.get('real_broker_verified') is not True):
            raise ValueError('Authorized scoring bridge must pass a real broker preflight and be live')
        os.environ.pop('HUANYU_SCHEME01_SCORE_HTTP_CONFIG',None)
        os.environ['HUANYU_SCHEME01_SCORE_QUEUE']=str(queue)


def main():
    code=Path(os.environ['HUANYU_CODE_ROOT']);run=Path(os.environ['HUANYU_RUN_ROOT'])
    recipe=json.loads((code/'configs/mtp_framework_run.json').read_text())
    args=arguments(recipe,code,run,sys.argv[1],int(os.environ['HUANYU_NODES']))
    configure_score_transport(recipe)
    from huanyu_duplex.framework_data import HuanyuEventDataset
    rows=HuanyuEventDataset(code/'scheme01-inputs/train.jsonl').rows
    if recipe.get('full_selected_data') or recipe.get('debug_selected_data'):
        if len(rows) != recipe['input_rows'] or len({r['id'] for r in rows}) != len(rows):
            raise ValueError('Full selected manifest row identity/count mismatch')
    elif len(rows)!=8 or len({r['gt']['source']['source_group'] for r in rows})!=8:
        raise ValueError('Expected eight distinct frozen training families')
    sys.argv=[str(code/'tools/train_duplex_gspo.py'),*args]
    from tools.train_duplex_gspo import main as train
    train()

if __name__=='__main__':main()