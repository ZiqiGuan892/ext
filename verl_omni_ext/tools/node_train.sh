#!/usr/bin/env bash
set -euo pipefail
# Timed all-thread stack dumping is optional debugging, not transport logic.
# Keep it off in long runs; r26 died during a partially written timed dump.
export HUANYU_SYNC_DIAGNOSTICS=0
# Shadow the old normalization until one mismatch per TP worker is captured.
# Both actor and rollout use stable normalization; the strict check stays on.
export HUANYU_SAMPLER_PROBABILITY_AUDIT=1
root="$HUANYU_CODE_ROOT"
export HUANYU_MODEL_FORWARD_GATHER_WAIT=$("$HUANYU_RUNTIME_PYTHON" - "$root/configs/mtp_framework_run.json" <<'PYPACING'
import json, sys
r=json.load(open(sys.argv[1])); enabled=r.get('model_forward_gather_wait',False)
assert type(enabled) is bool
assert not enabled or r.get('actor_backend')=='verl_sft_model'
print(int(enabled))
PYPACING
)
export HUANYU_MODEL_CHECKPOINT_AUDIT=$("$HUANYU_RUNTIME_PYTHON" - "$root/configs/mtp_framework_run.json" <<'PYAUDIT'
import json, sys
r=json.load(open(sys.argv[1]))
enabled=r.get('model_checkpoint_audit',False)
assert type(enabled) is bool
assert not enabled or r.get('actor_backend')=='verl_sft_model'
print(int(enabled))
PYAUDIT
)
export HUANYU_MODEL_MEMORY_AUDIT=$("$HUANYU_RUNTIME_PYTHON" - "$root/configs/mtp_framework_run.json" <<'PYMEMORY'
import json, sys
r=json.load(open(sys.argv[1])); enabled=r.get('model_memory_audit',False)
assert type(enabled) is bool
assert not enabled or r.get('actor_backend')=='verl_sft_model'
print(int(enabled))
PYMEMORY
)
export HUANYU_MODEL_MEMORY_FRACTION=$("$HUANYU_RUNTIME_PYTHON" - "$root/configs/mtp_framework_run.json" <<'PYFRACTION'
import json, sys
r=json.load(open(sys.argv[1])); fraction=r.get('model_memory_fraction')
if fraction is not None:
    assert type(fraction) in (float, int) and 0 < fraction <= 1
    assert r.get('actor_backend')=='verl_sft_model'
    print(float(fraction))
PYFRACTION
)
helper="$root/third_party/huanyu-extension/verl_omni_ext/models/qwen3_6_huanyu/examples/job_bootstrap.py"
python_bin="$HUANYU_RUNTIME_PYTHON"
resolved=$($python_bin "$root/tools/mtp_runtime/topology.py" --hosts "$VC_WORKER_HOSTS" --nodes "$HUANYU_NODES")
IFS=, read -ra node_ips <<< "$resolved"
head_ip=${node_ips[0]}
local_ip=${node_ips[$VC_TASK_INDEX]}
address="$head_ip:6381"
# Ray appends a timestamped session and sockets/plasma_store; Linux AF_UNIX
# paths must fit in 107 bytes, including those suffixes.
ray_run_key=$(printf '%s' "${HUANYU_SCOPE_ID}:${HUANYU_REQUEST_ID}" | sha256sum)
export RAY_TMPDIR="/tmp/hvr-${ray_run_key:0:16}"
mkdir -p "$RAY_TMPDIR"
# ray stop applies only inside this dedicated platform node allocation.
cleanup() {
 local code=$?
 trap - EXIT
 set +e
 "$python_bin" "$root/tools/mtp_runtime/runtime_evidence.py" --stage exit
 "$python_bin" -m ray.scripts.scripts stop --force >/dev/null 2>&1
 "$python_bin" - "$HUANYU_RUN_ROOT" "$VC_TASK_INDEX" "$code" <<'PY'
import json,sys,time
from pathlib import Path
root=Path(sys.argv[1]);folder=root/'nodes';folder.mkdir(exist_ok=True)
p=folder/f'node{sys.argv[2]}.json';q=p.with_suffix('.tmp')
q.write_text(json.dumps({'node':int(sys.argv[2]),'exit_code':int(sys.argv[3]),'at':time.time()}));q.replace(p)
PY
 exit "$code"
}
trap cleanup EXIT
"$python_bin" "$root/tools/mtp_runtime/runtime_evidence.py" --stage startup
# A same-job recovery may replace a still-running entry. The allocation is
# dedicated to this receiver: clear its previous Ray workers before preflight.
"$python_bin" -m ray.scripts.scripts stop --force >/dev/null 2>&1
"$python_bin" "$root/tools/mtp_runtime/cleanup_owned.py"
"$python_bin" "$root/tools/mtp_runtime/cleanup_archived_profiles.py"
"$python_bin" "$helper" check-devices
"$python_bin" "$root/tools/mtp_runtime/preflight.py" --output "$HUANYU_RUN_ROOT/bootstrap/runtime-node$VC_TASK_INDEX.json"
validation_mode=$("$python_bin" -c 'import json,sys;print(json.load(open(sys.argv[1])).get("validation_mode","training"))' "$root/configs/mtp_framework_run.json")
if [[ "$validation_mode" == actor_performance ]]; then
 bash "$root/tools/mtp_runtime/node_actor_performance.sh" "$head_ip"
 exit 0
fi
[[ "$validation_mode" == training ]]
ASCEND_RT_VISIBLE_DEVICES=0 "$python_bin" "$root/tools/probe_sampler_probability.py" --device npu:0 \
 --output "$HUANYU_RUN_ROOT/bootstrap/sampler-probability-node$VC_TASK_INDEX.json"
PYTORCH_NPU_ALLOC_CONF=expandable_segments:False VLLM_ASCEND_ENABLE_NZ=0 ASCEND_RT_VISIBLE_DEVICES=0 \
 "$python_bin" "$root/tools/probe_sleep_layout.py" --output "$HUANYU_RUN_ROOT/bootstrap/sleep-layout-node$VC_TASK_INDEX.json"
PYTORCH_NPU_ALLOC_CONF=expandable_segments:False ASCEND_RT_VISIBLE_DEVICES=0 \
 "$python_bin" "$root/tools/probe_weight_transport.py" --output "$HUANYU_RUN_ROOT/bootstrap/weight-transport-node$VC_TASK_INDEX.json"
# Original resource pool reserves 3 CPU per NPU. Do not cap a 16-NPU
# node at 48 CPU: TaskRunner/TQ need CPU outside those placement groups.
# Use Ray's own cgroup-aware CPU discovery, matching its default startup.
ray_cpus=$("$python_bin" -c 'from ray._private.utils import get_num_cpus; print(get_num_cpus())')
"$python_bin" - "$HUANYU_RUN_ROOT" "$VC_TASK_INDEX" "$ray_cpus" <<'PYCPU'
import json,os,sys
from pathlib import Path
Path(sys.argv[1], 'bootstrap', f'ray-cpu-node{sys.argv[2]}.json').write_text(json.dumps({
 'ray_detected_cpus':float(sys.argv[3]), 'affinity_cpus':len(os.sched_getaffinity(0)),
 'framework_placement_group_cpus':48, 'source':'ray._private.utils.get_num_cpus'}))
PYCPU
if [[ "$VC_TASK_INDEX" == 0 ]]; then
 "$python_bin" -m ray.scripts.scripts start --head --node-ip-address "$local_ip" --port 6381 \
   --num-cpus "$ray_cpus" --resources '{"NPU":16}' --object-store-memory 2147483648 --include-dashboard false --disable-usage-stats
else
 "$python_bin" "$helper" wait-head --address "$address" --timeout 600
 "$python_bin" -m ray.scripts.scripts start --address "$address" --node-ip-address "$local_ip" \
   --num-cpus "$ray_cpus" --resources '{"NPU":16}' --object-store-memory 2147483648 --disable-usage-stats
fi
timeout 900 "$python_bin" "$helper" wait-cluster --address "$address" \
 --expected-ips "$resolved" --local-ip "$local_ip" --mode all --timeout 600
if [[ "$VC_TASK_INDEX" == 0 ]]; then
 scheme01=$("$python_bin" -c 'import json,sys;print(int(json.load(open(sys.argv[1])).get("scheme01",False)))' "$root/configs/mtp_framework_run.json")
 if [[ "$scheme01" == 1 ]]; then
  cp "$root/configs/mtp_framework_run.json" "$HUANYU_RUN_ROOT/recipe.json"
  "$python_bin" "$root/tools/train_scheme01.py" "$address" > "$HUANYU_RUN_ROOT/trainer.log" 2>&1
 else
 "$python_bin" "$root/tools/make_framework_demo.py" \
  --source /opt/huawei/dataset/workspace_lyj_guiyang/0328/MindSpeed-MM-huanyu-duplex-rl-20261107/experimental/huanyu_duplex_rl/data/behavior_demo/train.jsonl \
  --output "$HUANYU_RUN_ROOT/framework-demo.jsonl" --copies 2
 mapfile -t recipe < <("$python_bin" - "$root/configs/mtp_framework_run.json" <<'PYRECIPE'
import json,sys
r=json.load(open(sys.argv[1]));assert type(r["steps"]) is int and r["steps"]>0
assert type(r["save_freq"]) is int and r["save_freq"]>0
assert isinstance(r["resume_from"],str) and "\n" not in r["resume_from"]
assert type(r.get("max_checkpoints",1)) is int and r.get("max_checkpoints",1)>0
assert type(r.get("checkpoint_audit",False)) is bool
print(r["steps"]);print(r["save_freq"]);print(r["resume_from"])
print(r.get("max_checkpoints",1));print(int(r.get("checkpoint_audit",False)))
backend=r.get("actor_backend","native_sft");assert backend in ("native_sft","verl_sft_model");print(backend)
PYRECIPE
 )
 [[ ${#recipe[@]} == 6 ]]
 resume_args=()
 checkpoint_args=(--max-checkpoints "${recipe[3]}")
 if [[ "${recipe[4]}" == 1 ]]; then checkpoint_args+=(--checkpoint-audit); fi
 if [[ -n "${recipe[2]}" ]]; then resume_args=(--resume-from "${recipe[2]}"); fi
 mapfile -t profile_steps < <("$python_bin" - "$root/configs/mtp_framework_run.json" <<'PYPROFILE'
import json, sys
r=json.load(open(sys.argv[1]));steps=r.get('profile_steps',[2])
assert isinstance(steps,list) and steps and all(type(s) is int and 0<s<=r['steps'] for s in steps)
for s in steps:print(s)
PYPROFILE
 )
 [[ ${#profile_steps[@]} -gt 0 ]]
 cp "$root/configs/mtp_framework_run.json" "$HUANYU_RUN_ROOT/recipe.json"
 "$python_bin" "$root/tools/train_duplex_gspo.py" \
  --checkpoint /opt/huawei/dataset/qwen35_ckpt_lyj_guiyang/omni/sft_1021_stage1/2000 \
  --demo "$HUANYU_RUN_ROOT/framework-demo.jsonl" \
  --framework-flow --actor-backend "${recipe[5]}" --activation-recompute --train-batch-size 4 --mini-batch-size 2 --ppo-epochs 2 \
  --output "$HUANYU_RUN_ROOT/training" --steps "${recipe[0]}" --save-freq "${recipe[1]}" "${resume_args[@]}" "${checkpoint_args[@]}" --train-scope llm --nodes "$HUANYU_NODES" --devices-per-node 16 \
  --group-size "$((HUANYU_NODES * 8))" --cases 2 --rollout-tp 4 --rollout-memory .5 --max-model-len 8192 --lr 1e-6 \
  --ray-address "$address" --wandb --rollout-rs seq_max_k2 --rollout-rs-threshold 2.5 \
  --weight-sync-shm-steps 1 --weight-sync-audit-steps 0 1 --profile-steps "${profile_steps[@]}" \
  > "$HUANYU_RUN_ROOT/trainer.log" 2>&1
 fi
else
 "$python_bin" - "$HUANYU_RUN_ROOT" <<'PY'
import json,sys,time
from pathlib import Path
root=Path(sys.argv[1]);deadline=time.monotonic()+48*3600
while not (root/'nodes/node0.json').exists():
 if time.monotonic()>deadline:raise TimeoutError('Head did not finish within forty-eight hours')
 if (root/'failure/node0.json').exists():raise RuntimeError('Head bootstrap failed')
 time.sleep(5)
raise SystemExit(json.loads((root/'nodes/node0.json').read_text())['exit_code'])
PY
fi