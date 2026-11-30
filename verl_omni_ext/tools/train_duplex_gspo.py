"""Run original VeRL Omni v1 sync trainer with native Huanyu train/infer."""
import argparse
import logging
import os
from pathlib import Path
logging.getLogger('torch_npu.env').addFilter(lambda record:False)


def configure_scheme01_runtime(cfg, runtime_env, environ=None):
    """Give nested framework reward actors the same transport as rollout actors."""
    from omegaconf import OmegaConf
    environ = os.environ if environ is None else environ
    transports = {name: environ[name] for name in
                  ('HUANYU_SCHEME01_SCORE_HTTP_CONFIG', 'HUANYU_SCHEME01_SCORE_QUEUE')
                  if environ.get(name)}
    if len(transports) != 1:
        raise ValueError('Cloud scheme01 requires exactly one scoring transport')
    runtime_env.setdefault('env_vars', {}).update(transports)
    # RewardLoopWorker inherits the Ray JOB environment, not rollout.custom.
    # force_add handles the original structured Hydra runtime_env mapping.
    for name, value in transports.items():
        OmegaConf.update(cfg, 'ray_kwargs.ray_init.runtime_env.env_vars.' + name,
                         value, force_add=True)
    # Pass only the transport locator; credentials remain in the HTTP service.


def main():
    import ray
    import transfer_queue as tq
    from omegaconf import OmegaConf
    p=argparse.ArgumentParser()
    flow=p.add_mutually_exclusive_group()
    flow.add_argument('--framework-flow',dest='framework_flow',action='store_true',default=True,
                      help='Default: original dataset/AgentLoop/TQ/mini-batch/checkpoint lifecycle')
    flow.add_argument('--legacy-diagnostic-flow',dest='framework_flow',action='store_false',
                      help='Explicit historical engineering diagnostic; bypasses full framework data lifecycle')
    p.add_argument('--actor-backend', choices=['native_sft', 'verl_sft_model'], default='native_sft',
                   help='verl_sft_model: original VeRL actor lifecycle with SFT model and forward only')
    p.add_argument('--train-batch-size',type=int)
    p.add_argument('--mini-batch-size',type=int)
    p.add_argument('--ppo-epochs',type=int,default=1)
    p.add_argument('--epochs',type=int)
    p.add_argument('--warmup-steps',type=int,default=0)
    p.add_argument('--lr-scheduler-type',choices=['constant','cosine'],default='constant')
    p.add_argument('--min-lr-ratio',type=float,default=0.0)
    p.add_argument('--keep-tail-batch',action='store_true')
    p.add_argument('--missing-reward-mask', action='store_true')
    p.add_argument('--max-missing-rewards-per-group', type=int, default=2)
    p.add_argument('--max-missing-reward-fraction', type=float, default=.05)
    p.add_argument('--debug-missing-reward-sample', default=None,
                   help='Single-step acceptance only: inject unavailable scores for members 0 and 1')
    p.add_argument('--validation-manifest')
    p.add_argument('--validation-frequency',type=int,default=5)
    p.add_argument('--validation-debug-samples',type=int,choices=[0,10],default=0,
                   help='Independent stratified debug subset; formal validation remains 100')
    p.add_argument('--resume-from')
    p.add_argument('--validate-only', action='store_true', help='Native validation-only checkpoint restore acceptance')
    p.add_argument('--save-freq',type=int)
    p.add_argument('--max-checkpoints',type=int,default=1)
    p.add_argument('--checkpoint-audit',action='store_true',help='Verify local model/optimizer/RNG fingerprints at checkpoint restore')
    p.add_argument('--checkpoint',required=True);p.add_argument('--demo',required=True)
    p.add_argument('--output',required=True);p.add_argument('--steps',type=int,default=3)
    p.add_argument('--lr',type=float,default=1e-6)
    p.add_argument('--memory-audit',action='store_true',help='Record rank0 first-backward native FSDP memory snapshots')
    p.add_argument('--activation-recompute',action='store_true',help='Enable non-reentrant decoder recomputation in the selected actor backend')
    p.add_argument('--rollout-memory',type=float,default=.62)
    p.add_argument('--reward',default='huanyu_duplex.reward_plugin:mock_group_reward')
    p.add_argument('--system-prompt-file', help='Run-level UTF-8 system prompt; defaults to the frozen Chinese benchmark prompt')
    p.add_argument('--audio-aug-config',help='JSON/YAML containing the original SFT duplex_audio_aug config')
    p.add_argument('--train-scope',choices=['last_layer','llm'],default='last_layer')
    p.add_argument('--nodes',type=int,default=1)
    p.add_argument('--devices-per-node',type=int,default=8)
    p.add_argument('--group-size',type=int,default=4)
    p.add_argument('--cases',type=int,default=2)
    p.add_argument('--rollout-tp',type=int,default=2)
    p.add_argument('--rollout-layout',choices=['pool','single'],default='pool',
                   help='pool: original VeRL replica manager on every card; single: old diagnostic only')
    p.add_argument('--rollout-rs',choices=['seq_max_k2'],default=None,
                   help='Explicitly enable the archived VeRL whole-trajectory rejection rule')
    p.add_argument('--rollout-rs-threshold',type=float,default=2.5)
    p.add_argument('--weight-sync-shm-steps',type=int,nargs='*',default=[],
                   help='Explicit CPU shared-memory verification steps; otherwise original IPC capability gate')
    p.add_argument('--weight-sync-audit-steps',type=int,nargs='*',default=[],
                   help='Optional full source/runtime SHA audit; disabled in normal steady-state sync')
    p.add_argument('--max-model-len',type=int,default=8192)
    p.add_argument('--ray-address',default='local')
    p.add_argument('--wandb',action='store_true')
    p.add_argument('--project-name',default='huanyu-duplex')
    p.add_argument('--experiment-name')
    p.add_argument('--profile-steps',type=int,nargs='+',help='Detailed NPU traces on selected steps >=2')
    p.add_argument('--profile-ranks',type=int,nargs='*',help='Default: first rank per node outside profiled rollout; empty disables actor profiling')
    p.add_argument('--profile-replicas',type=int,nargs='*',help='Default: first TP group per node outside profiled actors; empty disables rollout profiling')
    args=p.parse_args()
    from huanyu_duplex.training_scope import validate_topology
    if args.actor_backend == 'verl_sft_model' and not args.framework_flow:
        raise ValueError('The VeRL actor model backend requires the original framework flow')
    if not args.framework_flow:
        validate_topology(args.nodes,args.devices_per_node,args.group_size,args.cases,args.rollout_tp)
    elif args.nodes<1 or args.devices_per_node<1 or args.rollout_tp<1 or args.devices_per_node%args.rollout_tp:
        raise ValueError('Expected complete node-local TP groups')
    args.output=str(Path(args.output).resolve())
    from huanyu_duplex.performance import configure_profile
    configure_profile(vars(args))
    if args.framework_flow:
        from huanyu_duplex.framework_config import build_config
        from huanyu_duplex.framework_runner import HuanyuTaskRunner
        from verl.trainer.main_ppo import run_ppo
        from verl.trainer.constants_ppo import get_ppo_ray_runtime_env
        options={k:v for k,v in vars(args).items() if v is not None}
        cfg=build_config(options)
        options['runtime_env']=get_ppo_ray_runtime_env(cfg)
        options['runtime_env'].setdefault('env_vars',{})['TRANSFER_QUEUE_ENABLE']='1'
        if args.reward in ('huanyu_duplex.scheme01_reward:score', 'huanyu_duplex.scheme01_b1:score', 'huanyu_duplex.scheme01_b1:score_behavior', 'huanyu_duplex.scheme01_b02:score', 'huanyu_duplex.scheme01_c:score'):
            configure_scheme01_runtime(cfg, options['runtime_env'])
        cfg.actor_rollout_ref.rollout.custom=options
        cfg.ray_kwargs.ray_init.address=args.ray_address
        if args.ray_address=='local':
            if args.nodes!=1:raise ValueError('Multi-node run needs the existing platform Ray cluster')
            cfg.ray_kwargs.ray_init.num_cpus=24
            OmegaConf.update(cfg,'ray_kwargs.ray_init.resources',{'NPU':args.devices_per_node},force_add=True)
        try:run_ppo(cfg,HuanyuTaskRunner)
        finally:ray.shutdown()
        return
    from huanyu_duplex.continuous_trainer import HuanyuContinuousTrainer
    cfg=OmegaConf.create({'algorithm':{'adv_estimator':'grpo','use_kl_in_reward':False},
        'critic':{'enable':False},'actor_rollout_ref':{'actor':{'use_kl_loss':False},
            'rollout':{'temperature':.7},'model':{'path':args.checkpoint}},
        'data':{'train_batch_size':args.cases,'gen_batch_size':args.cases},'skip':{},
        'transfer_queue':{'enable':True},
        'global_profiler':{'steps':args.profile_steps,'profile_continuous_steps':False},
        'trainer':{'project_name':'huanyu-duplex','experiment_name':Path(args.output).name,
            'logger':['console','wandb'] if args.wandb else ['console'],'total_epochs':1,'val_before_train':False,'test_freq':-1,
            'save_freq':args.steps,'critic_warmup':0,
            'v1':{'trainer_mode':'sync','sync':{'parameter_sync_step':1},
                  'sampler':{'max_off_policy_threshold':None,'max_off_policy_strategy':'wait',
                             'sampler_kwargs':{}}}}})
    # Reuse the archived framework's environment policy, including BOTH HCCL
    # auto port allocators. Respect inherited overrides exactly as upstream does.
    from verl.trainer.constants_ppo import get_ppo_ray_runtime_env
    runtime_env=get_ppo_ray_runtime_env(cfg)
    runtime_env.setdefault('env_vars',{})['TRANSFER_QUEUE_ENABLE']='1'
    options={**vars(args),'runtime_env':runtime_env}
    from verl.workers.config.rollout import RolloutConfig
    rollout=OmegaConf.structured(RolloutConfig(name='huanyu_duplex',
        tensor_model_parallel_size=args.rollout_tp,n_gpus_per_node=args.devices_per_node,
        nnodes=args.nodes,temperature=.7,enable_prefix_caching=False,layered_summon=True,
        custom=options))
    cfg.actor_rollout_ref.rollout=rollout
    trainer=None
    ray_options={'runtime_env':runtime_env,'address':args.ray_address}
    if args.ray_address=='local':
        if args.nodes!=1:raise ValueError('Multi-node runs must connect to the platform Ray cluster')
        ray_options.update(num_cpus=24,resources={'NPU':args.devices_per_node},include_dashboard=False,
            object_store_memory=1024**3,_temp_dir='/tmp/huanyu-gspo-ray-'+str(os.getpid()))
    ray.init(**ray_options)
    try:
        tq.init(OmegaConf.create({'backend':{'storage_backend':'SimpleStorage',
            'SimpleStorage':{'total_storage_size':1024,'num_data_storage_units':1}}}))
        trainer=HuanyuContinuousTrainer(cfg,options)
        trainer.init()
        trainer.fit(agent_loop_manager=trainer.rollout)
    finally:
        if trainer is not None:trainer.close()
        tq.close();ray.shutdown()


if __name__=='__main__':main()