"""Test scheduler slice capture and per-row sampled logprobs without starting vLLM."""

import importlib
import asyncio
import sys
from pathlib import Path
from types import ModuleType, SimpleNamespace
from unittest.mock import patch

import pytest
import torch


EXT = Path(__file__).resolve().parents[2] / "verl_omni_ext"


@pytest.fixture
def modules():
    with patch.dict(sys.modules):
        for name in list(sys.modules):
            if name == "verl_omni_ext" or name.startswith("verl_omni_ext."):
                del sys.modules[name]
        for part in ("", "features", "features.fullduplex", "features.fullduplex.rollout"):
            name = "verl_omni_ext" + ("." + part if part else "")
            package = ModuleType(name)
            package.__path__ = [str(EXT.joinpath(*part.split(".")))]
            sys.modules[name] = package
        patchkit = ModuleType("verl_omni_ext._patchkit")
        patchkit.idempotent_patch = lambda **opts: lambda fn: fn
        sys.modules[patchkit.__name__] = patchkit
        yield (importlib.import_module("verl_omni_ext.features.fullduplex.context_worker_buffer"),
               importlib.import_module("verl_omni_ext.features.fullduplex.rollout.vllm_omni_worker_patch"))


def record(buffer, sid, seq, prior, index, offset, plen, ids, base):
    header = {"session_id": sid, "seq": seq, "runtime_config": {"scheme01_actor_temperature": 0.5},
              "payload": {"prior_unit": prior, ("prior_unit_index" if prior else "scheme01_unit_index"): index}}
    tensor = torch.arange(base, base + len(ids) * 3).to(torch.bfloat16).reshape(-1, 3)
    full_ids = [0] * offset + ids + [0] * (plen - offset - len(ids))
    buffer.record_slice(header, "request-" + sid, offset, plen, torch.tensor(ids), tensor, full_ids, 9)
    return tensor


def test_collect_prior_live_partial_chunks_and_release(modules):
    buf, _ = modules
    record(buf, "a", 1, True, 0, 0, 1, [88], 0)
    a = record(buf, "a", 2, False, 0, 1, 6, [10, 9, 9], 10)
    buf.record_sample("a", 2, 42, -0.5, False)  # runner discards an intermediate prefill output
    b = record(buf, "a", 2, False, 0, 4, 6, [9, 11], 20)
    record(buf, "a", 2, False, 0, 4, 6, [9, 11], 20)  # repeated scheduled slice
    buf.record_sample("a", 2, 7, -0.8, False)
    assert buf.b800_context_live_tokens(None, "a", 0) == {"sampled_ids": [7], "prompt_length": 6}
    packet = buf.b800_take_context_inputs(None, "a", 1, 1)
    assert packet["shape"] == [3, 3]
    assert packet["bf16"] == torch.cat([a[1:], b[:1]]).view(torch.uint16).numpy().tobytes()
    prior, live = packet["appends"]
    assert prior["audio_spans"] == []
    assert (live["seq"], live["offset"], live["prefill_lengths"], live["audio_spans"]) == (2, 1, [3, 2], [[1, 4]])
    assert live["sampled_ids"] == [7] and live["sampled_trainable"] == [True]
    assert buf.sampling_owner("request-a", 2) is None and buf._pending_bytes == 0


def test_reject_conflicting_prefill_and_incomplete_transfer(modules):
    buf, _ = modules
    record(buf, "b", 7, False, 0, 0, 5, [9, 9], 0)
    with pytest.raises(ValueError, match="conflicting repeated"):
        record(buf, "b", 7, False, 0, 0, 5, [9, 9], 20)
    with pytest.raises(ValueError, match="incomplete"):
        buf.b800_take_context_inputs(None, "b", 0, 1)
    buf.discard("b")
    assert not buf._sessions and not buf._requests and buf._pending_bytes == 0


def test_scheduled_preprocess_uses_actual_runner_tensor_without_disk(modules, tmp_path, monkeypatch):
    buf, worker = modules
    monkeypatch.setenv("HUANYU_ENGINE_EMBED_CACHE_DIR", str(tmp_path))
    helper = SimpleNamespace(sessions={("e", 0): object()}, _audio_embedding_placeholder_token_id=lambda: 9)
    model = SimpleNamespace(_duplex_data_plane_helper=lambda: helper, _minicpmo50_duplex_tp0=lambda: True)
    duplex = {"data_plane": True, "session_id": "e", "seq": 1, "payload": {"prior_unit": True, "prior_unit_index": 0},
              "runtime_config": {"scheme01_context_prefill": True, "scheme01_actor_temperature": 0.7}}
    ids = torch.tensor([8, 9, 7])
    embeds = torch.arange(12).to(torch.bfloat16).reshape(3, 4)
    def native(model, placeholders, input_embeds=None, **kwargs):
        if kwargs["duplex_token_offset"] >= kwargs["duplex_prompt_len"]:
            return None
        return ids, embeds, {"duplex": {"prefill_success": True, "duplex_prompt_token_ids": [0, *ids.tolist()]}}
    pre = worker._patch_50_duplex_input_snapshot(native)
    for offset in (1, 4):
        pre(model, torch.zeros_like(ids), request_id="req-e", duplex=duplex, duplex_token_offset=offset, duplex_prompt_len=4)
    packet = buf.b800_take_context_inputs(None, "e", 1, 0)
    assert packet["appends"][0]["input_ids"] == ids.tolist()
    assert packet["bf16"] == embeds[1:2].view(torch.uint16).numpy().tobytes()
    assert not list(tmp_path.iterdir())
    buf.discard("e")
    assert helper.sessions == {}


def test_sampler_reports_pre_gate_logits_at_actor_temperature(modules):
    buf, worker = modules
    record(buf, "c", 3, False, 0, 0, 3, [10, 9, 11], 0)
    model = SimpleNamespace(model_stage="llm", _minicpmo50_native_duplex_token_ids=lambda: {
        "unit_token_id": 10, "listen_token_id": 2},
        _minicpmo50_native_duplex_prompt_rows=lambda *args, **kw: [True])
    logits = torch.tensor([[1.5, -0.5, 0.25]])
    expected = torch.log_softmax(logits / 0.5, -1)[0, 2].item()
    def mask(self, values, metadata, rows):
        values.fill_(-torch.inf)
        values[0, 2] = 0.
    prepare = worker._wrap_prepare_duplex_sampling(mask, prefix="minicpmo50")
    rows = [SimpleNamespace(request_id="request-c", seq=3, row_idx=0)]
    metadata = SimpleNamespace(max_num_logprobs=None, logprob_token_ids={})
    prepare(model, logits, metadata, rows)
    sample_row = worker._patch_context_policy_draw(lambda *a, **kw: 2)  # native force-listen shortcut
    def native(model, values, metadata, **kwargs):
        emitted = sample_row(model, values[0:1], metadata, row_idx=0, token_ids={})
        return SimpleNamespace(sampled_token_ids=torch.tensor([[emitted]]))
    sample = worker._patch_50_sampler(native)
    sample(model, logits, metadata)
    row = buf.b800_take_context_inputs(None, "c", 0, 1)["appends"][0]
    assert row["sampled_log_probs"] == pytest.approx([expected])
    assert row["sampled_trainable"] == [False]


@pytest.mark.parametrize("path,trainable", [("sampled", True), ("latched", False), ("projected", False), ("greedy", False)])
def test_policy_draw_ownership(modules, path, trainable):
    _, worker = modules
    model = SimpleNamespace(_verl_context_sampling_rows={0: "context"}, _verl_context_drawn={})
    def native(model, values, metadata, **kw):
        if path == "latched":
            return 1
        if path == "projected":
            drawn = int(torch.multinomial(values, 1).item())
            return (drawn + 1) % values.numel()
        if path == "greedy":
            return int(torch.argmax(values).item())
        torch.multinomial(values, 1)
        return int(torch.multinomial(values, 1).item())
    sample = worker._patch_context_policy_draw(native)
    sample(model, torch.tensor([[2., 1., 3.]]), None, row_idx=0, token_ids={})
    assert model._verl_context_drawn[0] is trainable


@pytest.mark.parametrize("head_probs,expected", [
    ([0., .98, .02, 0.], True),   # open listen/speak gate, nucleus retains listen
    ([0., 1., 0., 0.], False),    # VAD gate allows only listen
])
def test_protocol_gate_before_nucleus(modules, head_probs, expected):
    _, worker = modules
    model = SimpleNamespace(_verl_context_sampling_rows={0: "context"}, _verl_context_drawn={})
    def native(model, values, metadata, **kw):
        torch.multinomial(torch.tensor(head_probs), 1)
        return int(torch.multinomial(torch.tensor([0., 1., 0., 0.]), 1).item())
    sample = worker._patch_context_policy_draw(native)
    emitted = sample(model, torch.zeros(1, 4), None, row_idx=0, token_ids={"listen_token_id": 1, "speak_token_id": 2})
    assert emitted == 1 and model._verl_context_drawn[0] is expected


def test_vllm_omni_idle_silence_allows_a_real_sample_in_the_reward_window(modules):
    buf, worker = modules
    listen, speak = 1, 2
    ids = {"unit_token_id": 3, "listen_token_id": listen, "speak_token_id": speak}
    record(buf, "live", 2, False, 0, 0, 1, [3], 0)
    live = dict(scheme01_context_prefill=True, is_speech=False, force_listen=False, final=False)
    payloads = [live, dict(live, force_listen=True), dict(live, final=True),
                {"is_speech": False}, dict(live, is_speech=True), live, live]
    rows = [SimpleNamespace(row_idx=i, payload=p, request_id="request-live" if i == 0 else str(i), seq=2)
            for i, p in enumerate(payloads)]
    model = SimpleNamespace(model_stage="llm", _minicpmo50_native_duplex_token_ids=lambda: ids,
                            _minicpmo50_native_duplex_prompt_rows=lambda *a, **kw: [True],
                            _minicpmo50_force_listen_applied_segments=None)
    metadata = SimpleNamespace(max_num_logprobs=None, logprob_token_ids={})
    before = torch.tensor([0., 2., 1., -3.]).repeat(len(rows), 1)
    logits = before.clone()

    def prepare_native(model, values, metadata, rows):
        applied = model._minicpmo50_force_listen_applied_segments = set()
        for row in rows:
            if row.payload["is_speech"]:
                continue
            values[row.row_idx] = -torch.inf
            values[row.row_idx, listen] = 0.
            # Row 5 simulates a mask from another source. Row 6 has no
            # local receipt, as on a TP rank that only participates in inference.
            if row.row_idx != 5:
                applied.add((row.request_id, row.seq))

    prepare = worker._wrap_prepare_duplex_sampling(prepare_native, prefix="minicpmo50")
    prepare(model, logits, metadata, rows)
    torch.testing.assert_close(logits[[0, 4, 6]], before[[0, 4, 6]])
    assert set(model._verl_minicpmo50_force_listen_report_logits) == {1, 2, 3, 5}
    assert (logits[[1, 2, 3, 5]].isfinite().sum(1) == 1).all()

    def native_draw(model, values, metadata, *, row_idx, token_ids):
        head_logits = values.clone()
        head_logits[:, [0, 3]] = -torch.inf
        torch.multinomial(head_logits.softmax(-1), 1)  # vllm-omni boundary pass
        return int(torch.multinomial(torch.tensor([0., 1., 0., 0.]), 1).item())  # top-p keeps listen

    sample_row = worker._patch_context_policy_draw(native_draw)
    def native_sampler(model, values, metadata, **kwargs):
        sampled = sample_row(model, values[:1], metadata, row_idx=0, token_ids=ids)
        return SimpleNamespace(sampled_token_ids=torch.tensor([[sampled]]))

    worker._patch_50_sampler(native_sampler)(model, logits[:1], metadata)
    receipt = buf.b800_take_context_inputs(None, "live", 0, 1)["appends"][0]
    assert receipt["sampled_ids"] == [listen] and receipt["sampled_trainable"] == [True]
    assert receipt["sampled_log_probs"] == pytest.approx([(before[0] / 0.5).log_softmax(-1)[listen].item()])


@pytest.mark.parametrize("picked", [1, 2])
def test_continuous_vad_leaves_b800_live_head_to_the_sampler(modules, picked):
    _, worker = modules
    listen, speak = 1, 2
    ids = {"listen_token_id": listen, "speak_token_id": speak}
    live = dict(scheme01_context_prefill=True, force_listen=False, final=False, is_speech=True)
    payloads = [live, dict(live, force_listen=True), dict(live, final=True), {"prior_unit": True}, {}, live]
    model = SimpleNamespace(_minicpmo50_duplex_row_payloads=dict(enumerate(payloads)),
                            _verl_context_sampling_rows={i: "owner" for i in range(5)}, _verl_context_drawn={})

    def native_gate(token_ids, *, chunk_tokens, user_speaking=None):
        if chunk_tokens:
            return "forbid", [listen, speak]
        return "allow", [listen] if user_speaking is True else [listen, speak]

    class Policy:
        unit_output_gate = worker._patch_context_unit_gate(native_gate)

    def native_row(model, logits, meta, *, row_idx, token_ids):
        mode, allowed = Policy.unit_output_gate(token_ids, chunk_tokens=[], user_speaking=True)
        assert mode == "allow"
        should_open = row_idx in (0, 5)
        assert allowed == ([listen, speak] if should_open else [listen])
        first_pass = torch.zeros_like(logits)
        first_pass[:, allowed] = 1
        torch.multinomial(first_pass, 1)
        second_pass = torch.zeros_like(logits)
        second_pass[:, picked if should_open else listen] = 1
        return int(torch.multinomial(second_pass, 1).item())

    sample = worker._patch_context_policy_draw(native_row)
    for row_idx in (1, 0, 2, 3, 5, 4, 0):
        out = sample(model, torch.zeros(1, 3), None, row_idx=row_idx, token_ids=ids)
        assert out == (picked if row_idx in (0, 5) else listen)
    assert model._verl_context_drawn == {0: True, 1: False, 2: False, 3: False, 4: False}
    assert all(p["is_speech"] is True for p in (payloads[0], payloads[1], payloads[2], payloads[5]))
    assert Policy.unit_output_gate(ids, chunk_tokens=[], user_speaking=True) == ("allow", [listen])

    def failing_body(model, logits, meta, *, row_idx, token_ids):
        assert Policy.unit_output_gate(ids, chunk_tokens=[speak], user_speaking=True) == ("forbid", [listen, speak])
        raise RuntimeError("interrupted sample")

    with pytest.raises(RuntimeError, match="interrupted sample"):
        worker._patch_context_policy_draw(failing_body)(model, torch.zeros(1, 3), None, row_idx=0, token_ids=ids)
    assert Policy.unit_output_gate(ids, chunk_tokens=[], user_speaking=True) == ("allow", [listen])


def test_online_stop_sees_worker_eos_when_http_has_only_boundary(modules, monkeypatch):
    buf, _ = modules
    stubs = {
        "vllm_omni.experimental.fullduplex.engine.messages": {"DuplexFence": object},
        "vllm_omni.experimental.fullduplex.output": {"get_duplex_output_decision": lambda output: None},
        "vllm_omni.experimental.fullduplex.request_client": {"DuplexRequestClient": SimpleNamespace(
            request_info=lambda response: (response["request_id"], None))},
        "vllm_omni.outputs": {"OmniRequestOutput": object},
    }
    for name, attrs in stubs.items():
        module = ModuleType(name)
        module.__dict__.update(attrs)
        sys.modules[name] = module
    driver_module = importlib.import_module("verl_omni_ext.features.fullduplex.rollout.driver")
    class Engine:
        async def open_duplex_session_async(self, sid, **kwargs):
            pass

        async def close_duplex_session_async(self, sid, **kwargs):
            pass

        async def append_duplex_input_async(self, sid, *, payload, **kwargs):
            self.prior = payload.get("prior_unit", False)
            assert payload.get("scheme01_context_prefill") is (None if self.prior else True)
            self.sent = False
            record(buf, sid, 1 if self.prior else 2, self.prior, 0,
                   0 if self.prior else 2, 2 if self.prior else 4, [8, 9], 0)
            if not self.prior:
                assert payload["force_listen"] is False
                for sampled in [4, 7, 6]:   # speak, turn_eos, chunk_eos
                    buf.record_sample(sid, 2, sampled, -0.5, False)
            return {"request_id": "request-" + sid}

        async def collect_duplex_data_plane_outputs_async(self, request_id, **kwargs):
            # Only the final boundary reaches this HTTP channel. In particular it
            # never exposes turn_eos to a driver relying on the cumulative list.
            if self.sent:
                return []
            self.sent = True
            completion = SimpleNamespace(token_ids=[3] if self.prior else [6], text="", finish_reason="stop")
            return [SimpleNamespace(outputs=[completion], multimodal_output={
                "duplex_native_decision": "listen" if self.prior else "speak"})]

        async def collective_rpc(self, method, *, kwargs, timeout):
            if method == "b800_discard_inputs":
                buf.discard(kwargs["session_id"])
                return [[]]
            return [[getattr(buf, method)(None, **kwargs), None]]

    driver = driver_module.DuplexSessionDriver(
        Engine(), session_id="d", fence=SimpleNamespace(epoch=1), input_sample_rate_hz=16000,
        silence_rms=0.01, collect_poll_timeout_s=0.1, max_empty_polls=1,
        decision_token_ids={"listen_token_id": 3, "speak_token_id": 4, "chunk_eos_token_id": 6, "turn_eos_token_id": 7},
        runtime_config={"scheme01_context_prefill": True, "scheme01_input_transport": "tq",
                        "duplex_prior_unit_count": 1, "duplex_stage_sampling_params": {"0": {"stop_token_ids": [3, 6]}}},
    )
    async def exercise():
        await driver.open()
        assert await driver.pump_prior_units() == 1
        assert driver.response_ids == []
        row = await driver.feed_unit(b"", is_speech=False, scheme01_unit=SimpleNamespace(
            index=0, valid_samples=1, segment_end=False, eof=False, lookahead=torch.empty(0).numpy()))
        assert row.token_ids == [4, 7, 6] and row.decision == "speak"
        packet = await driver.collect_context_inputs()
        assert packet["appends"][1]["sampled_ids"] == row.token_ids
        await driver.close()
        assert driver.result().log_probs == [-0.5] * 3
    asyncio.run(exercise())


def test_sampled_speak_keeps_its_body_in_the_same_live_prefill_unit(modules):
    _, worker = modules
    reward_pkg = ModuleType("verl_omni_ext.reward")
    reward_pkg.__path__ = [str(EXT / "reward")]
    sys.modules[reward_pkg.__name__] = reward_pkg
    b02 = importlib.import_module("verl_omni_ext.reward.duplex_audio.scheme01_b02")
    listen, speak, tts_bos, chunk_eos = 248088, 248089, 248086, 248091
    word = 101683
    payloads = [{"scheme01_unit_index": 0}, {"scheme01_unit_index": 0, "scheme01_context_prefill": True}]
    states = [SimpleNamespace(current_turn_ended=True, pending_speak_seed_close=False) for _ in payloads]
    model = SimpleNamespace(_minicpmo50_duplex_state_for_row=states.__getitem__,
                            _minicpmo50_duplex_payload_for_row=payloads.__getitem__)

    def native_finalize(model, row_idx, sampled, token_ids):
        state = states[row_idx]
        if sampled == speak and state.current_turn_ended and not payloads[row_idx].get("force_listen"):
            state.pending_speak_seed_close = True
        if sampled == listen and not state.current_turn_ended:
            return tts_bos
        return sampled

    finalize = worker._patch_context_speak_seed(native_finalize)
    token_ids = {"speak_token_id": speak}
    for row in range(len(states)):
        assert finalize(model, row, speak, token_ids) == speak
    assert states[0].pending_speak_seed_close is True
    assert states[1].pending_speak_seed_close is False

    def next_token(row, sampled):
        if states[row].pending_speak_seed_close:
            states[row].pending_speak_seed_close = False
            return chunk_eos
        return finalize(model, row, sampled, token_ids)

    def unit(index, ids, body=""):
        return dict(unit_index=index, token_ids=ids, phase="prefix" if index == 0 else "window",
                    decision_time_ms=b02.event_clock(index), text=body, turn_eos=bool(body))

    op = dict(kind="interruption", start_ms=1100, end_ms=1600)
    prefix = unit(0, [listen])
    assert next_token(0, word) == chunk_eos
    states[0].current_turn_ended = False
    projected = finalize(model, 0, listen, token_ids)
    assert projected == tts_bos
    with pytest.raises(b02.RewardUnavailable, match="Body output lacks the expected native speak token"):
        b02.response_timing({"decisions": [prefix, unit(1, [speak, chunk_eos]),
                                           unit(2, [projected, word], "确实")]}, op)

    assert next_token(1, word) == word
    timing = b02.response_timing({"decisions": [prefix, unit(1, [speak, word], "确实")]}, op)
    assert (timing["status"], timing["onset_unit"]) == ("scored", 1)
    states[1].current_turn_ended = False
    assert finalize(model, 1, listen, token_ids) == tts_bos
