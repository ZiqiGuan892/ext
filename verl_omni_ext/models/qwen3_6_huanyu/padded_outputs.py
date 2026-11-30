"""Keep vocabulary-sized padded logits out of nested tensor autograd.

The upstream padded path packs logits through nested.narrow/unbind/cat.
Its backward allocates another [batch,seq,vocab] buffer. Compute CE on the
existing dense storage instead and pack only scalar per-token outputs.
"""
import functools
import importlib
import os

import torch


def make_padded_output_adapter(original, runtime):
    @functools.wraps(original)
    def prepare(self, output, output_args, micro_batch, logits_processor_func):
        get = lambda key, default=False: runtime.tu.get_non_tensor_data(
            data=micro_batch, key=key, default=default
        )
        if (get('use_remove_padding', True) or get('use_fused_kernels')
                or get('distillation_use_topk') or get('distillation_only')
                or get('calculate_sum_pi_squared')
                or get('pad_mode', runtime.DatasetPadMode.NO_PADDING) != runtime.DatasetPadMode.NO_PADDING
                or isinstance(output.logits, runtime.DTensor)):
            return original(self, output, output_args, micro_batch, logits_processor_func)

        offsets = micro_batch['input_ids'].offsets()
        lengths = offsets.diff()
        logits = runtime._scale_logits_by_temperature(
            output.logits, output_args['temperature'][:, None, None],
            is_unit_temperature=output_args.get('temperature_is_one', False),
        )
        mask = torch.arange(logits.shape[1], device=logits.device)[None, :] < lengths[:, None]
        labels = torch.zeros(logits.shape[:2], dtype=torch.long, device=logits.device)
        labels[mask] = output_args['input_ids_rmpad_rolled']

        def pack(scalars):
            return torch.nested.nested_tensor_from_jagged(scalars[mask], offsets)

        result = {}
        entropy = get('calculate_entropy')
        if entropy:
            if self.engine_config.entropy_checkpointing:
                values = torch.utils.checkpoint.checkpoint(runtime.verl_F.entropy_from_logits, logits)
            else:
                values = runtime.verl_F.entropy_from_logits(logits)
            result['entropy'] = pack(values)
        # Entropy's backward also reads logits: preserve ownership if both
        # losses are requested. In the usual actor path entropy_coeff=0.
        values = runtime.logprobs_from_logits(logits=logits, labels=labels, inplace_backward=not entropy)
        result['log_probs'] = pack(values)
        return result

    prepare._huanyu_dense_logprobs = True
    return prepare


def install_huanyu_padded_outputs():
    runtime = importlib.import_module('verl.workers.engine.fsdp.transformer_impl')
    engine = runtime.FSDPEngineWithLMHead
    original = engine.prepare_model_outputs
    if getattr(original, '_huanyu_dense_logprobs', False):
        return original
    engine.prepare_model_outputs = make_padded_output_adapter(original, runtime)
    print(f'[huanyu-padded-outputs] installed pid={os.getpid()} dense CE; scalar packing only', flush=True)
    return engine.prepare_model_outputs
