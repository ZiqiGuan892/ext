"""Apply share's discrete policy to the logits from the live duplex Thinker."""

import importlib.util
import math
import sys
from contextvars import ContextVar
from contextlib import ExitStack
from functools import wraps
from hashlib import sha256
from pathlib import Path
from threading import Lock
from types import SimpleNamespace

from .scheme01_reference_audio import _vendor_imports


_active_draw = ContextVar("b800_share_draw", default=None)
_install_lock = Lock()


def _trace_draw(session_cls):
    # The vendored processor may import the session class inside apply(). Scope
    # the interception to the current context, including when used concurrently.
    with _install_lock:
        existing = session_cls._sample_one
        if hasattr(existing, "_b800_original"):
            return existing._b800_original

        @wraps(existing)
        def dispatch(sampler, *args, **kwargs):
            return (_active_draw.get() or existing)(sampler, *args, **kwargs)

        dispatch._b800_original = existing
        session_cls._sample_one = dispatch
        return existing


def _load_file(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class SharePolicy:
    """One worker-local policy definition, with one independent turn and RNG per session."""

    def __init__(self, model, tower, device):
        with tower.lock, _vendor_imports(tower.vendor):
            from duplex_force_listen import ForceListenLogitsProcessor, _Row, _Turn
            from duplex_session import HuanyuDuplexSession
            from duplex_vllm_engine import DuplexEngineConfig

            for cls in (ForceListenLogitsProcessor, HuanyuDuplexSession, DuplexEngineConfig):
                if not Path(sys.modules[cls.__module__].__file__).resolve().is_relative_to(tower.vendor):
                    raise ImportError(f"B800 sampler module outside configured share checkout: {cls.__module__}")
            # Use the real constructor to obtain the checkpoint-derived forbidden token set.
            self.processor = ForceListenLogitsProcessor(model.vllm_config, device, False)
            self.penalize_controls = DuplexEngineConfig(checkpoint=str(tower.checkpoint)).penalize_control_tokens
        if self.processor.tokens != tower.spec.tokens:
            raise ValueError("Share's sampler and audio frontend use different token tables")
        self.turn_cls, self.row_cls = _Turn, _Row
        self.spec = tower.spec
        share = tower.vendor.parents[1] / "huanyu_duplex"
        self.action_log_prob = _load_file("_b800_share_policy", share / "policy.py").action_log_prob
        self.probabilities = _load_file("_b800_share_reference", share / "sampler_reference.py")
        self.native_draw = _trace_draw(HuanyuDuplexSession)

    def session(self, device):
        import torch

        return SimpleNamespace(turn=self.turn_cls(seeded=True), ids=[], unit=-1,
                               generator=torch.Generator(device=device).manual_seed(1234))

    def step(self, session, config, index, logits):
        import torch

        turn = session.turn
        if index != session.unit:
            if index != session.unit + 1:
                raise RuntimeError(f"B800 sampler skipped unit {session.unit + 1}: got {index}")
            turn.choices.clear()
            session.ids.clear()
            turn.unit_index = session.unit = index
            if index == config["scheme01_shared_prefix_units"]:
                session.generator.manual_seed(config["scheme01_continuation_seed"])
        step = len(session.ids)
        before = list(turn.recent)
        ended = bool(turn.ended)
        replay = config.get("scheme01_prefix_replay") if index < config["scheme01_shared_prefix_units"] else None
        expected = None
        if replay is not None:
            expected = replay[str(index)]
            if step >= len(expected):
                raise ValueError(f"B800 replay has no recorded step {index}/{step}")
        raw = logprob = probability = None
        touched = False

        def draw(sampler, scores, recent, greedy=False):
            nonlocal raw, logprob, probability, touched, before
            if touched or greedy:
                raise RuntimeError("B800 expected one stochastic raw action per sampling step")
            touched = True
            before = list(recent)
            # The reference scorer snapshots the sampler's recent list immediately
            # before the draw. Its report also retains the unit-level starting state.
            policy_kwargs = dict(chunk_eos=self.spec.tokens["chunk_eos"], recent=list(recent),
                                 control_ids=self.spec.control_ids, forbidden=self.processor.forbidden,
                                 penalize_control_tokens=self.penalize_controls)
            if expected is not None:
                raw = expected[step]
                if type(raw) is not int or not 0 <= raw < scores.numel():
                    raise ValueError(f"B800 prefix has no raw action for sampled unit {index}/{step}")
                if raw != self.spec.tokens["chunk_eos"]:
                    recent.append(raw)
                    del recent[:-512]
                # A replayed, out-of-support action has probability zero.
                # Its sampling logprob stays absent and it never enters the loss.
                probability = math.exp(float(self.action_log_prob(scores, raw, **policy_kwargs)))
                return raw, probability
            # The vendor sampler uses the device default RNG. Isolate each live session's
            # state so interleaved sessions cannot consume each other's continuation draws.
            device = scores.device
            module = torch.random if device.type == "cpu" else getattr(torch, device.type)
            device_args = () if device.type == "cpu" else (device,)
            saved = module.get_rng_state(*device_args)
            try:
                module.set_rng_state(session.generator.get_state(), *device_args)
                raw, conditional = self.native_draw(sampler, scores, recent, greedy)
                session.generator.set_state(module.get_rng_state(*device_args))
            finally:
                module.set_rng_state(saved, *device_args)
            raw = int(raw)
            logprob = float(self.action_log_prob(scores, raw, **policy_kwargs))
            eos = self.spec.tokens["chunk_eos"]
            masses = self.probabilities.first_stage_masses(scores, eos)
            probability = float(self.probabilities.native_action_probability(raw, conditional, eos, masses))
            if not math.isfinite(logprob) or not math.isclose(math.exp(logprob), probability, rel_tol=2e-5, abs_tol=1e-7):
                raise ValueError(f"B800 raw action probability mismatch at {index}/{step}: logp={logprob}, native={probability}")
            return raw, conditional

        row = self.row_cls(turn, session.ids, False, False, 20,
                           penalize_control_tokens=self.penalize_controls)
        self.processor._rows = {0: row}
        marker = _active_draw.set(draw)
        try:
            chosen = self.processor.apply(logits.reshape(1, -1).clone())
            emitted = int(chosen.argmax().item())
        finally:
            _active_draw.reset(marker)
            self.processor._rows = {}
        if step >= len(turn.choices) or int(turn.choices[step]) != emitted:
            raise ValueError(f"Share did not record its emitted decision at {index}/{step}")
        if expected is not None and expected[step] != raw:
            raise ValueError(f"B800 prefix protocol/decision differs at {index}/{step}")
        if not touched and step != 19:
            raise ValueError(f"Unexpected unsampled share step {index}/{step}")
        sampled = touched and expected is None
        session.ids.append(emitted)
        action = dict(unit_index=index, step=step, policy="huanyu_native_two_pass_v1", token_id=emitted,
                    raw_token_id=raw, sampled=sampled, trainable=sampled, teacher_forced=touched and not sampled,
                    greedy=False, ended_before=ended, recent_before=before, logprob=logprob,
                    penalize_control_tokens=self.penalize_controls)
        if probability is not None:
            action["native_probability"] = probability
        return action


def prepare_batch(model, logits, nrows, discarded=()):
    """Draw only for rows whose outputs the scheduler will actually keep."""
    prepared = {}
    for i in range(nrows):
        if i in discarded:
            continue
        state = model._minicpmo50_duplex_state_for_row(i)
        binding = getattr(state, "_b800_sampling_context", None)
        if binding is None:
            continue
        ctx, identity, index = binding
        key = identity[0]
        tower, _ = state._scheme01_reference_audio
        if not hasattr(model, "_b800_share_policy"):
            model._b800_share_policy = SharePolicy(model, tower, logits.device)
        policy = model._b800_share_policy
        if not hasattr(state, "_b800_share_turn"):
            state._b800_share_turn = policy.session(logits.device)
        saved = getattr(model, "_verl_minicpmo50_force_listen_report_logits", {})
        scores = saved[i].reshape(-1) if i in saved else logits[i]
        action = policy.step(state._b800_share_turn, ctx, index, scores)
        action["session_id"] = key
        prepared[i] = (key, index, action, policy.spec.control_ids)
    return prepared


def sample_stage(original, model, logits, metadata, duplex_rows, token_ids, prepared, discarded):
    """Supply share's *emitted* ID at native row selection; preserve stage-0 bookkeeping.

    Passing a chosen raw ID as a one-hot logit through the native sampler would
    apply its independent turn/force-listen protocol for a second time.
    """
    choose = model._sample_minicpmo50_native_duplex_row
    record = model._record_minicpmo50_duplex_terminator
    selected, recorded = set(), set()
    missing = object()

    def replace(stack, name, value):
        old = vars(model).get(name, missing)
        setattr(model, name, value)
        if old is missing:
            stack.callback(delattr, model, name)
        else:
            stack.callback(setattr, model, name, old)

    def choose_row(*args, **kwargs):
        i = kwargs["row_idx"] if "row_idx" in kwargs else args[2]
        if i in discarded:
            return token_ids["listen_token_id"]
        if i not in prepared:
            return choose(*args, **kwargs)
        if i in selected:
            raise RuntimeError(f"B800 stage sampled row {i} twice")
        selected.add(i)
        return prepared[i][2]["token_id"]

    def track(original_record, terminal):
        def update(*args, **kwargs):
            i = kwargs["row_idx"] if "row_idx" in kwargs else args[0]
            if i in discarded:
                return
            if terminal and i in prepared:
                recorded.add(i)
            return original_record(*args, **kwargs)
        return update

    # These calls are synchronous within the model runner. Override the bound
    # methods only for this invocation and restore them even on cancellation.
    with ExitStack() as stack:
        replace(stack, "_sample_minicpmo50_native_duplex_row", choose_row)
        replace(stack, "_record_minicpmo50_duplex_terminator", track(record, True))
        generation = getattr(model, "_record_minicpmo50_duplex_generation_token", None)
        if generation is not None:
            replace(stack, "_record_minicpmo50_duplex_generation_token", track(generation, False))
        sampled = original(model, logits, metadata, duplex_rows=duplex_rows)
        if selected != prepared.keys() or sampled is None:
            raise RuntimeError("The installed duplex stage did not dispatch all B800 sampler rows")
        emitted = sampled.sampled_token_ids.reshape(-1).tolist()
        for i in selected - recorded:
            # Some versions invoke the recorder inside the replaced row method.
            record(i, emitted[i], token_ids)
    commit_batch(model, prepared, emitted)
    return sampled


_actions = {}
_lock = Lock()


def commit_batch(model, prepared, emitted):
    for i, (key, index, action, controls) in prepared.items():
        if emitted[i] != action["token_id"]:
            raise RuntimeError(f"B800 native protocol differs from share at {key}/{index}/{action['step']}: "
                               f"raw={action['raw_token_id']}, share={action['token_id']}, native={emitted[i]}")
        tp0 = getattr(model, "_minicpmo50_duplex_tp0", None)
        owner = not callable(tp0) or tp0()
        with _lock:
            if key not in _actions:
                _actions[key] = {"session_id": key, "_hash": sha256(), "_last": (-1, -1)}
                if owner:
                    policy = model._b800_share_policy
                    _actions[key].update(units=[], control_ids=sorted(controls),
                                         chunk_eos=policy.spec.tokens["chunk_eos"],
                                         forbidden=sorted(policy.processor.forbidden))
            record = _actions[key]
            last, step = record["_last"]
            if (index, action["step"]) not in ((last, step + 1), (last + 1, 0)):
                raise RuntimeError(f"Duplicate or missing B800 action in {key}/{index}")
            record["_last"] = (index, action["step"])
            record["_hash"].update(f"{index},{action['step']},{action['raw_token_id']},{action['token_id']}\n".encode())
            if owner:
                if index == len(record["units"]):
                    record["units"].append([])
                record["units"][index].append(action)


def b800_take_actions(self, session_id):
    with _lock:
        record = _actions.pop(session_id, None)
        if record is not None:
            record.pop("_last")
            record["digest"] = record.pop("_hash").hexdigest()
        return record
