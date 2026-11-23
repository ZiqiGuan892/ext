"""Use vLLM's existing 3D loader for unquantized Huanyu fused expert weights.

Native RoutedExperts splits each fused tensor into individual experts before
copying it. The same weight_loader supports an intact expert dimension, with
identical TP slicing and padding. Keep all mapping and copy operations native;
only avoid the Python loop and thousands of small device copies.
"""
from functools import wraps
import inspect
import os

_FLAG = '_huanyu_bulk_expert_load'
_REPORTED = False
_FALLBACK_REPORTED = False


def _plan(module, name, tensor):
    if not getattr(module, 'layer_name', '').startswith('thinker.llm.model.layers.'):
        return None
    if name not in {'gate_up_proj', 'down_proj'} or tensor.ndim != 3:
        return None
    if 'Unquantized' not in type(getattr(module, 'quant_method', None)).__name__:
        return None
    if getattr(module, 'quant_config', None) is not None:
        return None
    config = module.moe_config
    if not config.is_act_and_mul or config.moe_parallel_config.ep_size != 1:
        return None
    if getattr(module.expert_map_manager, 'num_fused_shared_experts', 0):
        return None
    qual_name = f'{module.layer_name}.{name}'
    plan = []
    for param_name, weight_name, part, shard in module.get_expert_mapping(include_fused=True):
        if weight_name not in qual_name:
            if plan:
                break
            continue
        resolved = qual_name.replace(weight_name, param_name)
        local = resolved.removeprefix(f'{module.layer_name}.')
        if local not in {'w13_weight', 'w2_weight'}:
            return None
        param = getattr(module, local, None)
        # Layerwise reload temporarily uses meta tensors and special loaders.
        if param is None or param.is_meta or param.shape[0] != tensor.shape[0]:
            return None
        fused = module._orient_fused_weight(tensor, module.is_fused_checkpoint_transposed)
        value = fused.chunk(2, dim=1)[part] if shard in {'w1', 'w3'} else fused
        plan.append((param, resolved, shard, local, value))
    return plan or None


def _wrap_load_weights(original):
    @wraps(original)
    def load_weights(self, weights):
        global _REPORTED, _FALLBACK_REPORTED
        for name, tensor in weights:
            plan = _plan(self, name, tensor)
            if plan is None:
                if (not _FALLBACK_REPORTED and tensor.ndim == 3
                        and name in {'gate_up_proj', 'down_proj'}
                        and self.layer_name.startswith('thinker.llm.model.layers.')):
                    print(f'[huanyu-bulk-expert-fallback] pid={os.getpid()} '
                          f'layer={self.layer_name} quant={type(self.quant_method).__name__} '
                          f'ep={self.moe_config.moe_parallel_config.ep_size} '
                          f'experts={tensor.shape[0]} '
                          f'local_experts={self.w13_weight.shape[0]} '
                          f'meta={self.w13_weight.is_meta}', flush=True)
                    _FALLBACK_REPORTED = True
                yield from original(self, [(name, tensor)])
                continue
            for param, resolved, shard, local, value in plan:
                success = param.weight_loader(
                    param=param, loaded_weight=value, weight_name=resolved,
                    shard_id=shard, expert_id=0, return_success=True)
                if not success:
                    raise RuntimeError(f'Huanyu bulk expert loader rejected {resolved}: {shard}')
                # Preserve the native generator's names, order, and multiplicity.
                for _ in range(tensor.shape[0]):
                    yield local
            if not _REPORTED:
                print(f'[huanyu-bulk-expert-load] pid={os.getpid()} '
                      f'layer={self.layer_name} tensor={name} '
                      f'experts={tensor.shape[0]} copies={len(plan)}', flush=True)
                _REPORTED = True
    setattr(load_weights, _FLAG, True)
    return load_weights


def install_bulk_expert_load():
    if os.environ.get('HUANYU_BULK_EXPERT_LOAD', '0') != '1':
        return False
    from vllm.model_executor.layers.fused_moe.routed_experts import RoutedExperts
    original = RoutedExperts.load_weights
    if getattr(original, _FLAG, False):
        return False
    if tuple(inspect.signature(original).parameters) != ('self', 'weights'):
        raise RuntimeError('Unsupported RoutedExperts.load_weights signature')
    RoutedExperts.load_weights = _wrap_load_weights(original)
    print(f'[huanyu-bulk-expert-install] pid={os.getpid()} installed=true', flush=True)
    return True
