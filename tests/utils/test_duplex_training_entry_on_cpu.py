"""Check the arguments passed to VeRL without starting Ray or loading a model."""

import os
import shlex
import shutil
import subprocess
from pathlib import Path

import pytest


ROOT = Path(__file__).resolve().parents[2]
ENTRY = ROOT / "verl_omni_ext/run_duplex_audio_train.sh"


def dry_run(*args, **overrides):
    env = {key: os.environ[key] for key in ("PATH", "SYSTEMROOT", "TMP", "TEMP", "HOME") if key in os.environ}
    env.update(PROJECT_ROOT="/train", HUANYU_RUN_DIR="/train/runs/test")
    env.update(overrides)
    return subprocess.run(
        [shutil.which("bash"), ENTRY.as_posix(), "--dry-run", *args],
        env=env, capture_output=True, text=True, encoding="utf-8",
    )


def config(*args, **env):
    result = dry_run(*args, **env)
    assert result.returncode == 0, result.stderr
    argv = shlex.split(result.stdout)
    assert argv[:3] == [env.get("PYTHON", "python3"), "-m", "verl_omni.trainer.main_omni"]
    return dict(arg.split("=", 1) for arg in argv[3:])


@pytest.mark.parametrize("mode,dataset,builder,scorer,trainer,precompute", [
    ("b800", "Scheme01B800Dataset", "duplex_audio", "duplex_audio_reward", "duplex_audio_sync", "1"),
    ("prefill", "Scheme01B800Dataset", "duplex_audio", "duplex_audio_reward", "duplex_audio_sync", "1"),
    ("stream_forward", "DuplexNQNADataset", "default", "stream_reward", "omni_sync", "0"),
])
def test_recipe(mode, dataset, builder, scorer, trainer, precompute):
    cfg = config("--mode=" + mode, DUPLEX_REPLY_META_BUILDER="duplex_audio_prefill")
    assert cfg["data.custom_cls.name"] == dataset
    assert cfg["++actor_rollout_ref.rollout.duplex.reply_meta_builder"] == builder
    assert cfg["reward.reward_manager.name"] == scorer
    assert cfg["trainer.v1.trainer_mode"] == trainer
    assert cfg["trainer.nnodes"] == "1"
    assert cfg["trainer.n_gpus_per_node"] == "16"
    assert cfg["actor_rollout_ref.rollout.agent.num_workers"] == "4"
    assert cfg["++ray_kwargs.ray_init.runtime_env.env_vars.HUANYU_USE_PRECOMPUTE"] == f'"{precompute}"'
    assert cfg["data.train_batch_size"] == cfg["actor_rollout_ref.actor.ppo_mini_batch_size"] == "8"
    assert cfg["++actor_rollout_ref.rollout.duplex.max_units"] == "1200"
    assert cfg["data.shuffle"] == "false"
    assert cfg["trainer.test_freq"] == "5"
    assert cfg["actor_rollout_ref.rollout.calculate_log_probs"] == "true"
    assert cfg["actor_rollout_ref.rollout.val_kwargs.do_sample"] == "true"
    if mode in ("b800", "prefill"):
        data_dir = "/opt/huawei/dataset/workspace_lyj_guiyang/0328/huanyu_rl_share_20261117"
        train_file = "train_prefill.jsonl" if mode == "prefill" else "train.jsonl"
        assert cfg["data.train_files"] == f"['{data_dir}/{train_file}']"
        val_file = "valid_prefill.jsonl" if mode == "prefill" else "valid.jsonl"
        assert cfg["data.val_files"] == f"['{data_dir}/{val_file}']"
    else:
        assert cfg["data.train_files"].endswith("/duplex_aqa")
        assert cfg["reward.reward_model.enable"] == "false"
    if mode == "b800":
        assert cfg == config()


def test_modes_only_differ_in_input_reward_and_output():
    prefill = config("--mode=prefill")
    plain = config("--mode=b800")
    stream = config("--mode=stream_forward")

    def differences(other):
        return {key for key in prefill.keys() | other.keys() if prefill.get(key) != other.get(key)}

    manifests = {"data.train_files", "data.val_files"}
    assert differences(plain) == manifests
    stream_only = {
        "data.custom_cls.path", "data.custom_cls.name", "++actor_rollout_ref.rollout.duplex.reply_meta_builder",
        "trainer.v1.trainer_mode", "trainer.experiment_name", "trainer.default_local_dir",
        "reward.custom_reward_function.name", "reward.custom_reward_function.path",
        "reward.reward_manager.name", "reward.reward_model.enable_resource_pool",
    }
    worker_vars = {
        "HUANYU_USE_PRECOMPUTE", "LD_PRELOAD", "SCHEME01_SCORE_HTTP_CONFIG", "STREAMING_REWARD_SCORER",
        "MISSING_REWARD_MASK", "MAX_MISSING_REWARDS_PER_GROUP", "MAX_MISSING_REWARD_FRACTION",
        "DEBUG_MISSING_REWARD_SAMPLE", "DEBUG_SELECTED_DATA", "GENRM_FALLBACK_ON_ERROR", "GENRM_DUMP_DIR",
    }
    assert differences(stream) <= manifests | stream_only | {
        f"++ray_kwargs.ray_init.runtime_env.env_vars.{key}" for key in worker_vars
    }


def test_llm_reward_pool_and_last_override():
    cfg = config("--mode=stream_forward", "--ray-address=head:6379", "trainer.total_training_steps=75",
                 "actor_rollout_ref.rollout.tensor_model_parallel_size=8", STREAMING_REWARD_SCORER="llm")
    assert cfg["reward.reward_model.enable_resource_pool"] == "true"
    assert cfg["reward.reward_model.nnodes"] == "1"
    assert cfg["trainer.nnodes"] == "1"
    assert cfg["reward.reward_model.n_gpus_per_node"] == cfg["trainer.n_gpus_per_node"] == "16"
    assert cfg["++ray_kwargs.ray_init.address"] == '"head:6379"'
    assert cfg["trainer.total_training_steps"] == "75"
    assert cfg["actor_rollout_ref.rollout.agent.num_workers"] == "2"


def test_invalid_mode():
    result = dry_run("--mode=typo")
    assert result.returncode == 2 and "--mode=" in result.stderr
