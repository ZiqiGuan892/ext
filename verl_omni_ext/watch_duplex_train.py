#!/usr/bin/env python3
"""Run the B800/FSDP Bash launcher on the Ray head and resume failed attempts."""

import argparse
import json
import os
import re
import signal
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path


TRACKER = "latest_checkpointed_iteration.txt"
CONTENTS = "[model,optimizer,extra]"
STEP_LINE = re.compile(rb"\bstep:\s*(\d+)\s+-\s")


def log(message):
    print(f"[duplex-watch {datetime.now():%Y-%m-%d %H:%M:%S}] {message}", flush=True)


def latest_checkpoint(root, world_size):
    """Only consider steps published by the synchronous veRL checkpoint writer."""
    steps = {}
    for path in root.glob("global_step_*"):
        match = re.fullmatch(r"global_step_([0-9]+)", path.name)
        if match and path.is_dir():
            steps[int(match[1])] = path
    marker = root / TRACKER
    if not marker.exists() and not steps:
        return None
    try:
        published = int(marker.read_text().strip())
    except (FileNotFoundError, ValueError) as exc:
        raise RuntimeError(f"Cannot verify a committed checkpoint: missing or invalid {marker}") from exc
    for step in sorted((s for s in steps if 0 < s <= published), reverse=True):
        path = steps[step]
        required = [path / "data.pt"]
        required.extend(path / "actor" / f"{part}_world_size_{world_size}_rank_{rank}.pt"
                        for rank in range(world_size) for part in ("model", "optim", "extra_state"))
        missing = next((p for p in required if not p.is_file() or not p.stat().st_size), None)
        if missing is None:
            return path
        log(f"Skipping incomplete {path.name}: {missing.name} missing or empty")
    raise RuntimeError(f"No complete {world_size}-rank checkpoint at or below published step {published} in {root}")


def step_number(checkpoint):
    return int(checkpoint.name.removeprefix("global_step_")) if checkpoint else 0


def stop_group(process):
    # Children of this launcher only. The shared Ray daemons are separate.
    for sig in (signal.SIGTERM, signal.SIGKILL):
        try:
            os.killpg(process.pid, sig)
        except ProcessLookupError:
            break
        if sig == signal.SIGTERM:
            deadline = time.monotonic() + 15
            while time.monotonic() < deadline:
                process.poll()
                try:
                    os.killpg(process.pid, 0)
                except ProcessLookupError:
                    break
                time.sleep(0.2)
    process.wait()


def run_attempt(command, env, run_dir, start_step, stall_timeout, lock_fd):
    console = run_dir / "console.log"
    offset = console.stat().st_size if console.is_file() else 0
    progress = start_step
    last_progress = time.monotonic()
    process = subprocess.Popen(command, env=env, start_new_session=True, pass_fds=(lock_fd,))
    try:
        if not stall_timeout:
            return process.wait()
        while True:
            try:
                return process.wait(timeout=min(10, stall_timeout))
            except subprocess.TimeoutExpired:
                pass
            step = progress
            if console.is_file():
                with console.open("rb") as stream:
                    stream.seek(offset if os.fstat(stream.fileno()).st_size >= offset else 0)
                    for line in stream:
                        if not line.endswith(b"\n"):
                            break
                        offset = stream.tell()
                        match = STEP_LINE.search(line)
                        if match:
                            step = max(step, int(match[1]))
            if step > progress:
                progress, last_progress = step, time.monotonic()
            if time.monotonic() - last_progress >= stall_timeout:
                log(f"No new training step in console.log for {stall_timeout}s (last step {progress}); stopping attempt")
                return 124
    finally:
        if process.poll() != 0:
            stop_group(process)


def supervise(args, run_dir, ckpt_root, lock_fd):
    env = dict(os.environ)
    forwarded = list(args.launch_args)
    if forwarded[:1] == ["--"]:
        forwarded.pop(0)
    overrides = dict(value.lstrip("+").split("=", 1) for value in forwarded if "=" in value)
    nodes = int(overrides.get("trainer.nnodes", env.get("NNODES", "4")))
    per_node = int(overrides.get("trainer.n_gpus_per_node", env.get("NUM_NPUS", env.get("NPUS_PER_NODE", "16"))))
    target = int(overrides.get("trainer.total_training_steps", env.get("TOTAL_TRAINING_STEPS", "75")))
    if min(nodes, per_node, target) < 1:
        raise ValueError("Specify positive node/device counts and a numeric training step target")
    if not any(arg.startswith("--ray-address=") for arg in forwarded):
        forwarded.insert(0, "--ray-address=" + (env.get("RAY_ADDRESS") or "auto"))
    env.update(NNODES=str(nodes), NPUS_PER_NODE=str(per_node), NUM_NPUS=str(per_node),
               TOTAL_TRAINING_STEPS=str(target), HUANYU_RUN_DIR=str(run_dir), DEFAULT_LOCAL_DIR=str(ckpt_root),
               SAVE_FREQ="10", CHECKPOINT_SAVE_CONTENTS=CONTENTS)
    done = ckpt_root / ".duplex-watch-completed"
    for attempt in range(1, args.max_restarts + 2):
        ckpt = latest_checkpoint(ckpt_root, nodes * per_node)
        step = step_number(ckpt)
        if step >= target:
            if step == target and done.is_file() and done.read_text().strip() == str(target):
                log(f"Training already completed at step {target}")
                return 0
            raise RuntimeError(f"{ckpt} already reaches target {target}; check the original job's final validation/exit")
        if args.require_checkpoint and ckpt is None:
            raise RuntimeError(f"No checkpoint in {ckpt_root}; --require-checkpoint precludes starting at step 0")
        mode = "resume_path" if ckpt else "disable"
        env["RESUME_MODE"] = mode
        command = ["bash", str(args.entry), *forwarded, "trainer.save_freq=10",
                   f"trainer.total_training_steps={target}", f"trainer.default_local_dir={json.dumps(str(ckpt_root))}",
                   f"actor_rollout_ref.actor.checkpoint.save_contents={CONTENTS}",
                   f"actor_rollout_ref.actor.checkpoint.load_contents={CONTENTS}",
                   "++actor_rollout_ref.actor.checkpoint.async_save=false", f"trainer.resume_mode={mode}",
                   "trainer.resume_from_path=" + (json.dumps(str(ckpt)) if ckpt else "null")]
        log(f"Attempt {attempt}: {nodes}x{per_node}, target {target}, checkpoint {ckpt or '(from scratch)'}")
        code = run_attempt(command, env, run_dir, step, args.stall_timeout, lock_fd)
        last = step_number(latest_checkpoint(ckpt_root, nodes * per_node))
        if last == target and code == 0:
            done.write_text(f"{target}\n")
            log(f"Training completed at step {target}")
            return 0
        if last >= target:
            raise RuntimeError(f"Step {last} was saved but training exited with {code}; check final validation and logs")
        if attempt > args.max_restarts:
            raise RuntimeError(f"Restart limit reached: exit={code}, last complete step={last}, target={target}")
        log(f"Attempt exited with {code}, last complete step {last}; retry in {args.retry_delay}s")
        time.sleep(args.retry_delay)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, required=True, help="Fixed run directory containing console.log")
    parser.add_argument("--checkpoint-dir", type=Path, help="Defaults to DEFAULT_LOCAL_DIR or RUN_DIR/checkpoints")
    parser.add_argument("--entry", type=Path, default=Path(__file__).with_name("run_duplex_audio_train.sh"))
    parser.add_argument("--require-checkpoint", action="store_true", help="Refuse a fresh run if no checkpoint exists")
    parser.add_argument("--max-restarts", type=int, default=5, help="Total automatic restarts (default 5)")
    parser.add_argument("--retry-delay", type=int, default=60, help="Seconds before retrying")
    parser.add_argument("--stall-timeout", type=int, default=3600,
                        help="Seconds without a new training step in console.log (default: 3600; 0 disables)")
    parser.add_argument("launch_args", nargs=argparse.REMAINDER, help="Original launcher arguments after --")
    args = parser.parse_args(argv)
    if os.name != "posix" or os.environ.get("VC_TASK_INDEX", "0") not in ("", "0"):
        parser.error("Run this supervisor on the Linux training head")
    if min(args.max_restarts, args.retry_delay, args.stall_timeout) < 0:
        parser.error("Restart count and time limits must be non-negative")
    args.entry = args.entry.resolve()
    if not args.entry.is_file():
        parser.error(f"Missing launcher {args.entry}; specify --entry")
    import fcntl

    run_dir = args.run_dir.resolve()
    ckpt_root = Path(args.checkpoint_dir or os.environ.get("DEFAULT_LOCAL_DIR") or run_dir / "checkpoints").resolve()
    run_dir.mkdir(parents=True, exist_ok=True)
    ckpt_root.mkdir(parents=True, exist_ok=True)
    with (ckpt_root / ".duplex-watch.lock").open("a+") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise RuntimeError(f"Another supervisor or training attempt holds the lock in {ckpt_root}") from None
        return supervise(args, run_dir, ckpt_root, lock.fileno())


if __name__ == "__main__":
    def interrupt(signum, frame):
        raise SystemExit(128 + signum)

    signal.signal(signal.SIGTERM, interrupt)
    signal.signal(signal.SIGINT, interrupt)
    try:
        sys.exit(main())
    except (RuntimeError, ValueError, OSError) as exc:
        log(f"Stopped: {exc}")
        sys.exit(1)
