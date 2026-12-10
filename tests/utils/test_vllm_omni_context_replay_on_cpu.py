import importlib.util
import importlib
import sys
import types
from pathlib import Path

import pytest
import torch


ROOT = Path(__file__).resolve().parents[2] / "verl_omni_ext"


def load(relative):
    path = ROOT / relative
    spec = importlib.util.spec_from_file_location("test_vllm_omni_" + path.stem, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


assembly = load("features/fullduplex/streaming_assembly.py")
binding = load("models/qwen3_6_huanyu/context_inputs.py")


def receipt(seq, kind, offset, obs, emitted, trainable, spans):
    return dict(seq=seq, kind=kind, offset=offset, prompt_length=offset + len(obs), input_ids=obs,
                prefill_lengths=[len(obs)], audio_spans=spans, sampled_ids=emitted,
                sampled_trainable=trainable, sampled_log_probs=[-0.125 * i for i in range(1, len(emitted) + 1)])


def packet():
    return {"shape": [5, 2], "appends": [
        receipt(1, "prior", 0, [10, 29, 29, 18], [33], [False], [(1, 3)]),
        receipt(2, "live", 4, [31, 29, 18], [33], [False], [(1, 2)]),
        receipt(3, "live", 7, [33, 29, 18], [80, 33], [True, True], [(1, 2)]),
        receipt(4, "live", 11, [33, 29, 18], [60], [False], [(1, 2)]),
    ]}


def assemble(p):
    return assembly.assemble_context_receipts(p, [{"unit_idx": i} for i in range(3)],
                                              shared_prefix_units=1, stop_unit=2, prompt_length=12, response_length=12)


def test_repoll_and_refeed_preserve_sampled_logits_once():
    row = assemble(packet())
    assert row.prompt_ids == [10, 29, 29, 18, 31, 29, 18, 33]
    assert row.response_ids == [29, 18, 80, 33, 29, 18, 60]
    assert row.response_mask == [0, 0, 1, 1, 0, 0, 0]
    assert row.response_logprobs == [0, 0, -.125, -.25, 0, 0, 0]
    assert row.scheduled_prefills == [(0, 4), (4, 7), (7, 10), (11, 14)]
    assert row.context_refeeds == []


def test_prior_provisional_tokens_replaced_at_native_seq2_offset():
    p = packet()
    prior = p["appends"][0]
    prior.update(sampled_ids=[41, 42], sampled_log_probs=[-.5, -.25], sampled_trainable=[False, False])
    aligned = assemble(p)
    assert aligned == assemble(packet())
    assert not {41, 42}.intersection(aligned.prompt_ids + aligned.response_ids)


@pytest.mark.parametrize("change", ["drop_probability", "rewind_two", "gap", "swapped_seq"])
def test_reject_unreplayable_trajectory(change):
    p = packet()
    last = p["appends"][-1]
    if change == "drop_probability":
        last["sampled_log_probs"].clear()
    if change == "rewind_two":
        last["offset"] -= 1
        last["prompt_length"] -= 1
    if change == "gap":
        last["offset"] += 4
        last["prompt_length"] += 4
    if change == "swapped_seq":
        last["seq"] = 1
    with pytest.raises(ValueError):
        assemble(p)


def test_variable_sized_native_rows_survive_tq_microbatch_padding():
    row = assemble(packet())
    ids = row.prompt_ids + row.response_ids
    audio = torch.arange(10, dtype=torch.bfloat16).view(5, 2)
    data = {"request_key": "abc", "shape": [5, 2], "bf16": audio.view(torch.uint16).numpy().tobytes()}
    kwargs = dict(duplex_context_ids=ids, duplex_context_spans=row.scheme01_audio_spans,
                  duplex_context_request_id="abc", duplex_context_prefills=row.scheduled_prefills)
    packed = binding.processor_inputs(torch.tensor([0, 0] + ids), data, kwargs, 2)
    packed = {k: torch.cat([v, v]) for k, v in packed.items()}
    batched = torch.tensor([[0] + ids + [0], [0, 0] + ids])
    samples, schedules, model_ids = binding.actor_samples(batched, packed, 2)
    assert model_ids is batched
    legacy = {k: v for k, v in packed.items() if k != "huanyu_context_refeed_heads"}
    assert binding.actor_samples(batched, legacy, 2)[2] is batched
    for i, (chunks, bounds) in enumerate(samples):
        assert torch.equal(torch.cat(chunks), audio)
        assert bounds == [(a + i + 1, b + i + 1) for a, b in row.scheme01_audio_spans]
    assert schedules[0] == ((0, 1), (1, 5), (5, 8), (8, 11), (12, 15), (16, 17))
    with pytest.raises(ValueError, match="scheduled vllm-omni trajectory"):
        binding.actor_samples(torch.tensor([[0, 0] + ids, [0, 0] + ids[:-1] + [91]]), packed, 2)
    padded = torch.tensor([[0] + ids + [0], [0, 0] + ids])
    attention = padded.ne(0)
    assert binding.actor_samples(padded, packed, 2, attention)[1] == schedules
    attention[0, 0], attention[0, 5] = True, False
    with pytest.raises(ValueError, match="actor attention"):
        binding.actor_samples(padded, packed, 2, attention)


@pytest.mark.parametrize("refeeds", [[(12, 90)], [(11, 90), (11, 80)], [(11, -1)]])
def test_refeed_must_identify_one_valid_prefill_head(refeeds):
    row = assemble(packet())
    ids = row.prompt_ids + row.response_ids
    kw = dict(duplex_context_ids=ids, duplex_context_request_id="r",
              duplex_context_spans=row.scheme01_audio_spans, duplex_context_prefills=row.scheduled_prefills,
              duplex_context_refeeds=refeeds)
    with pytest.raises(ValueError, match="re-feed"):
        binding.processor_inputs(torch.tensor(ids), {"request_key": "r"}, kw, 2)


def test_installed_actor_forward_injects_the_scheduled_tensor_and_preserves_gradients(monkeypatch):
    pkg = types.ModuleType("_context_test_huanyu")
    pkg.__path__ = [str(ROOT / "models/qwen3_6_huanyu")]
    monkeypatch.setitem(sys.modules, pkg.__name__, pkg)
    forward = importlib.import_module(pkg.__name__ + ".forward")

    class TinyActor(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.embedding = torch.nn.Embedding(100, 2)

        def get_input_embeddings(self):
            return self.embedding

        def forward(self, input_ids):
            self.spans = forward._ACTIVE_AUDIO.get()["scheduled_prefills"]
            return self.embedding(input_ids)

    model = TinyActor()
    forward.install_huanyu_forward(model, start_token_id=12, end_token_id=18, placeholder_token_id=29,
                                   encode_audio=lambda *a: pytest.fail("unexpected re-encoding"),
                                   use_precompute=True, image_token_id=50)
    row = assemble(packet())
    ids = torch.tensor([row.prompt_ids + row.response_ids])
    embeddings = torch.arange(10, dtype=torch.bfloat16).view(5, 2)
    kwargs = dict(duplex_context_ids=ids[0].tolist(), duplex_context_spans=row.scheme01_audio_spans,
                  duplex_context_request_id="r", duplex_context_prefills=row.scheduled_prefills)
    native = dict(request_key="r", shape=[5, 2], bf16=embeddings.view(torch.uint16).numpy().tobytes())
    output = model(ids, **binding.processor_inputs(ids, native, kwargs, 2))
    actual = torch.cat([output[0, a:b] for a, b in row.scheme01_audio_spans])
    assert torch.equal(actual, embeddings.float())
    assert model.spans == (tuple(row.scheduled_prefills),)
    output.sum().backward()
    assert not model.embedding.weight.grad[29].any()
    assert model.embedding.weight.grad[80].sum() > 0


@pytest.mark.parametrize("mixed", [False, True])
def test_native_refeeds_keep_policy_labels_through_tq_and_actor(monkeypatch, mixed):
    pkg = types.ModuleType("_context_refeed_test")
    pkg.__path__ = [str(ROOT / "models/qwen3_6_huanyu")]
    monkeypatch.setitem(sys.modules, pkg.__name__, pkg)
    forward = importlib.import_module(pkg.__name__ + ".forward")

    class Language(torch.nn.Module):
        layers = ()

        def forward(self, x, huanyu_gdn_segments):
            self.schedules = huanyu_gdn_segments
            return x.cumsum(dim=1)

    class Actor(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.embedding = torch.nn.Embedding(100, 3)
            self.head = torch.nn.Linear(3, 100)
            self.model = torch.nn.Module()
            self.model.language_model = Language()

        def get_input_embeddings(self):
            return self.embedding

        def forward(self, input_ids, attention_mask):
            self.seen = input_ids.clone()
            return self.head(self.model.language_model(self.embedding(input_ids) * attention_mask[..., None]))

    model = Actor()
    forward.install_huanyu_forward(model, start_token_id=12, end_token_id=18, placeholder_token_id=29,
                                   encode_audio=lambda *args: pytest.fail("online encoder used"),
                                   use_precompute=True, image_token_id=50)
    monkeypatch.setenv("HUANYU_GDN_STREAM_REFERENCE", "1")
    gdn = importlib.import_module(pkg.__name__ + ".qwen_precision.streaming_gdn_precision")
    tp = importlib.import_module(pkg.__name__ + ".qwen_precision.rollout_tp")
    with tp.rollout_tp_scope(1):
        gdn.install_actor(model, token_ids=(11, 13, 12, 18))
    audio = torch.arange(15, dtype=torch.bfloat16).reshape(5, 3) / 8
    batch, attention, packed, native, target_masks = [], [], [], [], []
    # One full decision re-injected in two scheduler slices, and one deferred
    # decision whose next input begins at a structural boundary.
    for pad, tail, span, slices in [(1, [80, 33, 90, 29, 18], (3, 4), [2, 3]),
                                   (2, [90, 29, 18], (1, 2), [3])]:
        p = packet()
        last = receipt(4, "live", 11, tail, [60], [True], [span])
        last["prefill_lengths"] = slices
        p["appends"][-1] = last
        result = assemble(p)
        assert result.context_refeeds == [(11, tail[0])]
        ids = result.prompt_ids + result.response_ids
        assert ids[11] == 33
        assert result.response_mask[11 - len(result.prompt_ids)] == 1
        assert result.response_logprobs[11 - len(result.prompt_ids)] == -.25
        assert sum(result.response_mask) == 3
        expected = [10, 29, 29, 18, 31, 29, 18, 33, 29, 18, 80] + tail + [60]
        right = 19 - len(ids) - pad
        native.append([0] * pad + expected + [0] * right)
        batch.append([0] * pad + ids + [0] * right)
        attention.append([False] * pad + [True] * len(ids) + [False] * right)
        target_masks.append([0] * (pad + len(result.prompt_ids)) + result.response_mask + [0] * right)
        kw = dict(duplex_context_ids=ids, duplex_context_spans=result.scheme01_audio_spans,
                  duplex_context_request_id="r", duplex_context_prefills=result.scheduled_prefills,
                  duplex_context_refeeds=result.context_refeeds)
        bundle = dict(request_key="r", shape=[5, 3], bf16=audio.view(torch.uint16).numpy().tobytes())
        packed.append(binding.processor_inputs(torch.tensor(batch[-1]), bundle, kw, 3))
    if mixed:
        plain_ids = [0, 10, 11, 12] + [28] * 12 + [18, 60, 0]
        plain_audio = torch.arange(36, dtype=torch.bfloat16).reshape(1, 12, 3)
        processor_module = importlib.import_module(pkg.__name__ + ".processor")
        proc = object.__new__(processor_module.HuanyuProcessor)
        proc.audio_start_token_id, proc.audio_end_token_id = 12, 18
        proc.config = {"text_config": {"hidden_size": 3}}
        payload = dict(request_key="plain", shape=[1, 12, 3], bf16=plain_audio.view(torch.uint16).numpy().tobytes())
        kw = dict(duplex_waveform_sha256="plain", scheme01_audio_spans=[(3, 15)], scheme01_audio_placeholder_id=28)
        packed.insert(1, proc.build_multi_modal_inputs(torch.tensor(plain_ids), {"scheme01_audio_bundle": payload}, kw))
        batch.insert(1, plain_ids)
        native.insert(1, plain_ids)
        attention.insert(1, [False] + [True] * 17 + [False])
        target_masks.insert(1, [0] * 17 + [1, 0])
    inputs = torch.tensor(batch)
    attn = torch.tensor(attention)
    fields = {k: torch.cat([row[k] for row in packed if k in row]) for k in set().union(*packed)}
    actual_logits = model(input_ids=inputs, attention_mask=attn, **fields)
    torch.testing.assert_close(model.seen, torch.tensor(native))
    torch.testing.assert_close(inputs, torch.tensor(batch))
    if mixed:
        assert model.model.language_model.schedules[1] == ((0, 17),)
    assert len(model.model.language_model.schedules[0]) > 1
    # Compare logprobs and gradients to a direct teacher-forced execution with
    # the actual Stage 0 inputs and the independently recorded sampled targets.
    expected_emb = model.embedding.weight[torch.tensor(native)].clone()
    for i, row in enumerate(native):
        if mixed and i == 1:
            expected_emb[i, torch.tensor(row) == 28] = plain_audio[0].float()
        else:
            expected_emb[i, torch.tensor(row) == 29] = audio.float()
    expected_logits = model.head((expected_emb * attn[..., None]).cumsum(dim=1))
    positions = torch.tensor(target_masks, dtype=torch.bool)[:, 1:]
    labels = inputs[:, 1:, None]

    def action_logprobs(logits):
        return logits[:, :-1].log_softmax(-1).gather(-1, labels).squeeze(-1)[positions]

    actual, expected = action_logprobs(actual_logits), action_logprobs(expected_logits)
    torch.testing.assert_close(actual, expected)
    params = tuple(model.parameters())
    for got, want in zip(torch.autograd.grad(actual.sum(), params),
                         torch.autograd.grad(expected.sum(), params), strict=True):
        torch.testing.assert_close(got, want)


@pytest.mark.parametrize("is_b800", [True, False])
def test_prior_budget_uses_the_deployed_policy_for_both_request_schemas(monkeypatch, is_b800):
    prior = load("features/fullduplex/rollout/prior_units.py")
    policy_module = types.ModuleType("vllm_omni.experimental.fullduplex.minicpmo50.policy")

    class Policy:
        @staticmethod
        def session_context_texts(instructions, has_reference, initial_text):
            assert (instructions, has_reference, initial_text) == ("system", False, None)
            return "ab", "c"

        @staticmethod
        def prior_turns_chunked_plan(turns, text_len, *, text_span_fn):
            assert turns == [{"role": "assistant", "text": "hello"}]
            return [
                {"kind": "text", "token_counts": {"boundary": 1, "text": text_len("hello")}},
                {"kind": "unit", "token_counts": {"boundary": 2, "audio": 12, "state": 1}},
            ]

    policy_module.MiniCPMO50DuplexPolicy = Policy
    monkeypatch.setitem(sys.modules, policy_module.__name__, policy_module)
    config = {"scheme01_context_prefill": True} if is_b800 else {}
    tokenizer = types.SimpleNamespace(encode=lambda s, *, add_special_tokens: list(s))
    prior.attach_chunked_prior_units(config, tokenizer, "system", None, [{"role": "assistant", "text": "hello"}])
    assert config["duplex_prior_unit_budgets"] == [9, 15]
    assert config["duplex_first_append_context_tokens"] == 9
    assert config["duplex_prior_unit_count"] == 2


def test_environment_selects_native_engine(monkeypatch, tmp_path):
    runtime = load("models/qwen3_6_huanyu/runtime_imports.py")
    name = "vllm_omni.model_executor.models.minicpmo_5_0.huanyu_audio"
    package = tmp_path.joinpath(*name.split(".")[:-1])
    package.mkdir(parents=True)
    for parent in (package, *package.parents):
        if parent == tmp_path:
            break
        (parent / "__init__.py").touch()
    (package / "huanyu_audio.py").write_text(
        "HuanyuFbankFeatureExtractor = HuanyuAudioEncoder = huanyu_project_and_fold = object\n"
    )
    with monkeypatch.context() as mp:
        for key in list(sys.modules):
            if key == "vllm_omni" or key.startswith("vllm_omni."):
                mp.delitem(sys.modules, key)
        mp.syspath_prepend(str(tmp_path))
        try:
            native = runtime.load_huanyu_native()
            assert Path(native.__file__) == package / "huanyu_audio.py"
            del native.HuanyuAudioEncoder
            with pytest.raises(ImportError, match="HuanyuAudioEncoder"):
                runtime.load_huanyu_native()
        finally:
            for key in list(sys.modules):
                if key == "vllm_omni" or key.startswith("vllm_omni."):
                    sys.modules.pop(key)
