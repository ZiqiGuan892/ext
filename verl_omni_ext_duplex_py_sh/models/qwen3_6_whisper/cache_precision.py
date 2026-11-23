"""Correct logical block indexing in the NPU hybrid cache.

The scheduler allocates logical blocks while attention exposes smaller
physical pages. Optional private buffers remain available for diagnosis.
"""
import os
from functools import wraps
import torch

def is_policy(owner):
 config=getattr(owner,'model_config',None)
 if config is None:config=getattr(getattr(owner,'vllm_config',None),'model_config',None)
 return 'qwen3.6' in str(getattr(config,'model','')).lower() and 'whisper' in str(getattr(config,'model','')).lower()

def private_buffers(runner,config):
 from vllm.v1.kv_cache_interface import AttentionSpec,MambaSpec
 specs=runner._get_layer_kv_cache_specs(config)
 if not any(isinstance(s,MambaSpec) for s in specs.values()) or not any(isinstance(s,AttentionSpec) for s in specs.values()):
  raise RuntimeError('Private hybrid cache requires both attention and Mamba layers')
 if not getattr(runner,'_q36_private_cache_budget_applied',False):
  raise RuntimeError('Private cache allocation requires the matching physical-memory budget')
 transfer=runner.vllm_config.kv_transfer_config
 if transfer is not None and getattr(transfer,'kv_connector',None)!='ExampleHiddenStatesConnector':
  raise RuntimeError('Private policy cache has not been validated with KV migration')
 if runner.use_sparse or runner.use_compress:
  raise RuntimeError('Private policy cache expects ordinary dense attention')
 required=sum(config.num_blocks*s.page_size_bytes for s in specs.values())
 if required>runner._q36_private_cache_available_bytes:
  raise RuntimeError(f'Private cache requires {required} bytes, budget is {runner._q36_private_cache_available_bytes}')
 runner.hybrid_with_attn_and_mamba=True
 buffers={name:torch.zeros(config.num_blocks*spec.page_size_bytes,dtype=torch.int8,device=runner.device)
          for name,spec in specs.items()}
 # Separate tensors also prevent block-zeroing in an attention layer from
 # touching a live Mamba state owned by a different cache group.
 if len({v.data_ptr() for v in buffers.values()})!=len(buffers):
  raise RuntimeError('Private cache allocations unexpectedly alias')
 print(f'[q36-cache] private contiguous hybrid buffers: layers={len(buffers)}, blocks={config.num_blocks}, bytes={sum(v.numel() for v in buffers.values())}',flush=True)
 return buffers

def planner_budget(available,groups):
 from vllm.v1.kv_cache_interface import UniformTypeKVCacheSpecs
 totals=[]
 for group in groups:
  spec=group.kv_cache_spec
  totals.append(sum((spec.kv_cache_specs[name] if isinstance(spec,UniformTypeKVCacheSpecs) else spec).page_size_bytes
                    for name in group.layer_names))
 return int(available*max(totals)/sum(totals)) if totals else available

def zero_attention_blocks(runner,block_ids):
 """Expand logical scheduler blocks to the backend's physical cache pages."""
 from vllm.v1.kv_cache_interface import AttentionSpec
 if not block_ids or not hasattr(runner,'kv_cache_config'):return
 ids=torch.as_tensor(block_ids,device=runner.device,dtype=torch.long)
 for group in runner.kv_cache_config.kv_cache_groups:
  spec=group.kv_cache_spec
  if not isinstance(spec,AttentionSpec):continue
  logical=spec.block_size
  for name in group.layer_names:
   for state in runner._iter_kv_cache_states(name):
    # Ascend stores separate K/V as [pages,tokens,heads,dim]. Also support
    # the ordinary combined K/V views without confusing a two-page cache.
    axis=1 if state.ndim==5 and state.shape[0]==2 else 0
    token_axis=2 if state.ndim==5 else 1
    physical=state.shape[token_axis]
    if physical<=0 or logical%physical:
     raise RuntimeError(f'Invalid logical/physical KV block sizes: {logical}/{physical}')
    ratio=logical//physical
    if min(block_ids)<0 or (max(block_ids)+1)*ratio>state.shape[axis]:
     raise RuntimeError('Logical KV block to clear is outside the physical cache')
    pages=(ids[:,None]*ratio+torch.arange(ratio,device=state.device)[None,:]).reshape(-1)
    state.index_fill_(axis,pages,0)
    if not getattr(runner,'_q36_zero_geometry_reported',False):
     runner._q36_zero_geometry_reported=True
     print(f'[q36-cache] logical KV zeroing: logical={logical}, physical={physical}, pages_per_block={ratio}',flush=True)

def install_zero_reference():
 if os.environ.get('MINICPMO_HYBRID_BLOCK_ZERO_REFERENCE','1')!='1':return False
 from vllm_omni.worker.gpu_model_runner import OmniGPUModelRunner
 original=OmniGPUModelRunner._torch_zero_attention_block_ids
 if getattr(original,'_q36_logical_blocks',False):return True
 @wraps(original)
 def zero(self,ids):
  return zero_attention_blocks(self,ids) if is_policy(self) else original(self,ids)
 zero._q36_logical_blocks=True
 OmniGPUModelRunner._torch_zero_attention_block_ids=zero
 print('[q36-cache] policy logical-to-physical KV block zeroing installed',flush=True)
 return True

def install():
 zero_installed=install_zero_reference()
 if os.environ.get('MINICPMO_PRIVATE_HYBRID_CACHE','0')!='1':return zero_installed
 from vllm_ascend.worker.worker import NPUWorker
 from vllm_ascend.worker.model_runner_v1 import NPUModelRunner
 original_budget=NPUWorker._scale_kv_cache_memory_for_multi_group
 if getattr(original_budget,'_q36_private_cache',False):return True
 original_allocate=NPUModelRunner._allocate_kv_cache_tensors
 @wraps(original_budget)
 def budget(self,available):
  if not is_policy(self):return original_budget(self,available)
  from vllm.v1.core.kv_cache_utils import get_kv_cache_groups
  # The 0.28.0 worker skips its per-layer scaling entirely. Apply the
  # physical layout budget explicitly on both supported planner variants.
  self.model_runner.supports_standardized_shared_kv_backing=False
  groups=get_kv_cache_groups(self.vllm_config,self.get_kv_cache_spec())
  result=planner_budget(available,groups)
  self.model_runner._q36_private_cache_budget_applied=True
  self.model_runner._q36_private_cache_available_bytes=available
  print(f'[q36-cache] physical cache budget: available={available}, planner={result}',flush=True)
  return result
 @wraps(original_allocate)
 def allocate(self,config):
  return private_buffers(self,config) if is_policy(self) else original_allocate(self,config)
 budget._q36_private_cache=True
 NPUWorker._scale_kv_cache_memory_for_multi_group=budget
 NPUModelRunner._allocate_kv_cache_tensors=allocate
 print('[q36-cache] private hybrid cache and matching memory planner installed',flush=True)
 return True
