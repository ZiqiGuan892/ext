from __future__ import annotations
#!/usr/bin/env python
# -*- coding: utf-8 -*-
#

import copy
import collections
import os
import pickle
import time
import traceback
import uuid
import warnings
from concurrent.futures import ThreadPoolExecutor, as_completed
from typing import Iterable

import numpy as np
import torch
from modelbest_audio_dataset.modelbest_sdk_toolkits import DatasetContext
from torchdata.datapipes.iter import IterDataPipe, SampleMultiplexer

from multimodal_common.dataset.audio.data_register import register_data_path
from multimodal_common.dataset.audio.mb_audio_dataset_v2.mb_audio_data_register_v2 import (
    mb_data_config_registry_v2,
    mb_data_filter_config_registry_v2,
)
from multimodal_common.dataset.audio.mb_audio_dataset_v2.mb_audio_dataset_v2 import SingleSource_MBAudioDataset_v2
from multimodal_common.dataset.audio.mb_audio_dataset_v3.mb_audio_dataset_v3 import SingleSource_MBAudioDataset_v3
from multimodal_common.dataset.audio.mbtable_dataset import SingleSourceMBTableMessagesIterableDataset
from multimodal_common.dataset.datapipe import UnpadCollectProcessor
from multimodal_common.dataset.build_then_collate import (
    BuildThenCollate,
    WORKER_DROPS_FIELD,
    register_qwen35_materializer_in_this_process,
)
from multimodal_common.dataset.audio.qwen35_dataset_progress import (
    QWEN35_DATASET_COMMIT_TOKENS_FIELD,
)
from multimodal_common.dataset.parquetdataset import get_node_info
from multimodal_common.utils.logger import init_logger

logger = init_logger()

QWEN35_PROGRESS_KEY_SEP = "###"
QWEN35_PROGRESS_KEY_FIELDS = 3

torch.set_num_threads(1)

def _omni_reproducible():
    return (os.environ.get("OMNI_DATALOADER") == "1"
            and os.environ.get("REPRODUCIBLE", "false").lower() == "true")


class Concater:
    def __init__(self, datapipe_list, collator, builder=None, build_in_thread=False):
        """
        Concater 用于按顺序拼接多个 DataPipe
        :param datapipe_list: 需要拼接的多个 DataPipe 或 SampleMultiplexer
        :param builder: [方案②-B] build_item 已下沉到 worker，需把 builder 一并传入
        """
        self.build_in_thread = build_in_thread
        self.datapipes = datapipe_list
        self.collator = collator
        self.builder = builder

    def __iter__(self):
        for datapipe in self.datapipes:
            if self.collator is not None:
                # [方案②-B] 与 build_datapipe 保持同一个 processor（num_workers 锁死 1）
                unpad_processor = BuildThenCollate(self.builder, self.collator)
                unpad_buffer_size = int(os.environ.get("MINICPMO_UNPAD_PROCESS_BUFFER_SIZE", "20"))
                if self.build_in_thread and os.environ.get("OMNI_DATALOADER") == "1":
                    datapipe = datapipe.process_filter_none(processor=unpad_processor)
                else:
                    datapipe = datapipe.parallel_process(
                        buffer_size=unpad_buffer_size, processor=unpad_processor,
                        num_workers=0 if self.build_in_thread else 1,
                        num_threads=1 if self.build_in_thread else 0,
                    )
            else:
                raise ValueError("collator=None is not supported after build_item was moved into the worker")
            concat_prefetch = 0 if _omni_reproducible() else int(os.environ.get("MINICPMO_CONCAT_PREFETCH", "200"))
            if concat_prefetch > 0:
                datapipe = datapipe.prefetch(concat_prefetch)
            yield from iter(datapipe)
            
class IterableWrapperIterDataPipe(IterDataPipe):
    def __init__(self, iterable, deepcopy=False):
        self.iterable = iterable
        self.deepcopy = deepcopy

    def __iter__(self):
        source_data = self.iterable
        if self.deepcopy:
            try:
                source_data = copy.deepcopy(self.iterable)
            except TypeError:
                warnings.warn(
                    "The input iterable can not be deepcopied, "
                    "please be aware of in-place modification would affect source data."
                )
        for data in source_data:
            key = '1###0###0'
            if isinstance(data, tuple) and len(data) == 2:
                (key, data) = data
                # key => ds_name###epoch###index

            if isinstance(data, Iterable):
                try:
                    for d in data:
                        yield (key + f'###{uuid.uuid1().hex}', d)
                except BaseException as exc:
                    if os.environ.get("OMNI_DATALOADER") == "1" and not isinstance(exc, Exception):
                        raise
                    logger.error(f'fetch data from generator error:\n{traceback.format_exc()}')
                    # yield (key + f'###{uuid.uuid1().hex}', None) 
                    continue
            else:
                yield (key + f'###{uuid.uuid1().hex}', data) 
        

    def __len__(self):
        return len(self.iterable)
    
    
class ItemBuilderDataPipe(IterDataPipe):
    """[方案②-B] build 职责已下沉到 CPU worker（BuildThenCollate，见 build_then_collate.py）。

    本 pipe 现在只做一件事：给每条样本打 ds_name 标签，载荷 (key, data) -> (key, data, ds_name)。
    builder 形参保留但不再调用，以免调用点签名漂移、减小与上游的 diff。

    为什么必须下沉：build_item 原本在主进程 cache daemon 线程（datapipe.py 的 cache thread）里跑，
    device_target=Ascend 且后台线程无昇腾 stream → 随机崩
    `Stream for stream id[0] has not been created` / `mem_manager_ is null`。
    见 docs/MiniCPM-O音频数据device隔离排查记录.md。
    """
    def __init__(self, iterable, builder=None, ds_name=None):
        self.iterable = iterable
        self.builder = builder      # 保留形参，不再使用
        self.ds_name = ds_name

    def _resolve_ds_name(self):
        # 与原 `self.iterable.iterable.ds_name` 等价（build_single_item_datapipe 把同一个
        # ds_name 同时喂给了 SingleSource_*Dataset(ds_name=) 和本 pipe），但用 getattr 链
        # 解耦，避免中间插 pipe 就 AttributeError。
        inner = getattr(self.iterable, 'iterable', None)
        return getattr(inner, 'ds_name', None) or self.ds_name

    def __iter__(self):
        ds_name = self._resolve_ds_name()
        try:
            for data in self.iterable:
                if self.builder is None:
                    # builder is None：原语义是整条透传（下游无 build），保持不变
                    yield data
                    continue
                try:
                    key, payload = data
                except Exception:
                    # 复刻原 :112 的解包在 per-sample try 内：坏样本只丢自己，仍在 multiplexer 上游
                    logger.error(f'unpack sample from {ds_name} error:\n{traceback.format_exc()}')
                    continue
                yield (key, payload, ds_name)
        except Exception as err:
            # 原 :127-131 的 fatal 兜底原样保留
            print(f"!! fatal error in {self.ds_name}, raised error in yielding data")
            logger.warning(f"!! fatal error in {self.ds_name}, raised error in yielding data")

            raise err


def _cat_promote(tensors):
    """[data-audio migration] `torch.cat(tensors, dim=0)` + 手工类型提升。

    源版 :321 是 `torch.concatenate(self.target, axis=0)`。**待拼列表的 dtype 本来就
    可能不一致**——`aduio_itembuilder._build_targets` 的四条分支里，`build_target`
    (源版 :2176) 用 `np.full(dtype=np.int32)` 出 int32，另三条
    (源版 :2219/:2292/:2454) 用 `torch.full_like(input_ids, -100)` 跟随 HF tokenizer
    的 int64。真 torch 的 cat/concatenate 会**自动提升到 int64**（已实测：
    `cat[int64,int32] -> int64`，与列表顺序无关），所以源版从不报错；最终又被 int32 的
    `f_tgt` 缓冲赋值收敛回 int32（实测赋值不改缓冲 dtype），数值语义无损。

    msadapter 的 `Concat` **不做隐式类型提升**，混合 dtype 直接崩：
        RuntimeError: KernelMod Init Failed: Concat
        [Kernel Attr] all same: 0, input(Int64,...,Int32,...)

    危害极隐蔽：异常在 `collater.pop()` 里被 `datapipe.process` 捕成
    `process_fn error` → **丢弃该 batch 继续取数**，进程健康、日志疯涨、就是不出
    batch（该 rank 的 iteration 恒为 0）。且它是**数据依赖**的：只有当一个 collate 桶
    里同时凑到走 int32 分支和走 int64 分支的样本才触发，短跑（5 step）撞不上，
    跑长必然撞上——这也是 8 卡 3/3 验收没能覆盖它的原因。

    这里**只在 dtype 不一致时**提升到 int64（复现 torch 的 promote），全同则原样拼接。
    不无条件 `.long()`：那会让「全 int32」的桶也变成 int64，偏离源版行为。
    """
    if len(tensors) > 1:
        dtypes = {t.dtype for t in tensors}
        if len(dtypes) > 1:
            tensors = [t.long() for t in tensors]
    return torch.cat(tensors, dim=0)


class UnpadCollator:
    def __init__(self, tokenizer, total_max_length, ncache=20, max_images=10000, force_batch=False, batch_size=None, insert_listen_speak=False):
        # 如果你在debug，请把ncache设置为2，要不等好久；正常训练默认是20
        
        # print("before setting ncache", ncache)
        # ncache = 2
        # print("after setting ncache", ncache)
        
        self.tokenizer = tokenizer
        self.total_max_length = total_max_length
        assert ncache > 1
        self.ncache = ncache
        self.max_images = max_images
        self.force_batch = force_batch
        if self.force_batch:
            assert isinstance(batch_size, int)
            self.batch_size = batch_size
        self.buffer = collections.OrderedDict()

        # self.insert_listen_speak = insert_listen_speak
        # if self.insert_listen_speak:
        #     self.listen_id = self.tokenizer.convert_tokens_to_ids('<|listen|>')
        #     self.speak_id = self.tokenizer.convert_tokens_to_ids('<|speak|>')
        #     self.im_end_id = self.tokenizer.convert_tokens_to_ids('<|im_end|>')
        #     self.audio_end_id = self.tokenizer.convert_tokens_to_ids('<|audio_end|>')
        #     self.assistant_id = self.tokenizer.convert_tokens_to_ids('▁assistant')
        #     self.unit_id = self.tokenizer.convert_tokens_to_ids('<unit>')

        self.clean()

    def clean(self):
        self.input_ids = []
        self.context = []
        self.target= []
        # 以下 是 image 需要
        self.pixel_values = []
        self.image_bounds = []
        self.tgt_sizes = []
        
        self.raw_datas = []
        self.sources = []
        self.keys = []

        # 以下是 audio 需要
        self.audio_features = []
        self.audio_feature_lens = []
        self.audio_bounds = []
        self.tts_bounds = []
        self.spk_bounds = []
        self.tts_input_ids_varlen = []
        self.tts_input_features_varlen = []
        self.streaming_tts_text_masks = []
        self.tts_split_times = []
        self.is_first_turn = []
        self.tts_split_lens = []
        self.tts_positions = []
        self.reference_audio = []
        # for video low_res
        # self.low_res_pixel_values = []
        # self.low_res_bounds = []
        # self.low_res_tgt_sizes = []

        # for audio

        self.total_length = 0
        self.should_pop = False

        self.listen_id = self.tokenizer.convert_tokens_to_ids('<|listen|>')
        self.speak_id= self.tokenizer.convert_tokens_to_ids('<|speak|>')

    def clean_buffer(self):
        self.buffer = collections.OrderedDict()

    def append_cache(self):
        _append = False
        # logger.warning(f"append_cache: buffer size={len(self.buffer)}, total_length={self.total_length}, total_max_length={self.total_max_length}")
        # cur_image_cnt = len(self.input_ids)
        for buf_key, buf_sample in self.buffer.items():
            # find best
            sample_length = len(buf_sample['input_ids'][0])
            if sample_length > self.total_max_length:
                logger.warning(f"append_cache: sample {buf_key} length={sample_length} is greater than total_max_length={self.total_max_length}, skip")
                del self.buffer[buf_key]
                continue

            image_count = (sum(len(image) > 0 for image in buf_sample['pixel_values'])
                           if os.environ.get('OMNI_DATALOADER') == '1' else 0)
            if (sample_length + self.total_length <= self.total_max_length
                    and (os.environ.get('OMNI_DATALOADER') != '1'
                         or len(self.pixel_values) + image_count <= self.max_images)):
                
                self.input_ids.append(buf_sample['input_ids'][0])
                #self.context.append(buf_sample['context'][0])
                self.target.append(buf_sample['target'][0])
                self.pixel_values.extend([i for i in buf_sample['pixel_values'] if len(i) > 0])
                self.raw_datas.append(buf_sample['raw_data'])
                self.sources.append(buf_sample.get('source', 'unk'))
                self.total_length += len(buf_sample['input_ids'][0])
                self.keys.append(buf_key)

                if 'audio_features' in buf_sample:
                    self.audio_features.extend(buf_sample['audio_features'])
                if 'audio_feature_lens' in buf_sample:
                    self.audio_feature_lens.extend(buf_sample['audio_feature_lens'])

                if 'audio_bounds' in buf_sample:
                    self.audio_bounds.append(buf_sample['audio_bounds'])
                
                # For tts in use group
                if 'tts_positions' in buf_sample: # compatible with duplex and simplex both
                    self.tts_positions.append(buf_sample['tts_positions'])
                if 'tts_input_features_varlen' in buf_sample:
                    self.tts_input_features_varlen.extend(buf_sample['tts_input_features_varlen'])
                
                # TTS depreciated group
                if 'spk_bounds' in buf_sample:
                    self.spk_bounds.append(buf_sample['spk_bounds'])
                if 'tts_bounds' in buf_sample:
                    self.tts_bounds.append(buf_sample['tts_bounds'])
                if 'tts_input_ids_varlen' in buf_sample:
                    self.tts_input_ids_varlen.extend(buf_sample['tts_input_ids_varlen'])
                if 'streaming_tts_text_masks' in buf_sample:
                    self.streaming_tts_text_masks.extend(buf_sample['streaming_tts_text_masks'])
                
                # For interleave tts, in use
                if 'tts_split_times' in buf_sample:
                    self.tts_split_times.extend(buf_sample['tts_split_times'])
                if 'is_first_turn' in buf_sample:
                    self.is_first_turn.extend(buf_sample['is_first_turn'])
                if 'tts_split_lens' in buf_sample:
                    self.tts_split_lens.extend(buf_sample['tts_split_lens'])
                    
                if 'image_bound' in buf_sample:
                    self.image_bounds.append(buf_sample['image_bound'])
                else:
                    self.image_bounds.append(torch.tensor([0], dtype=torch.int32)) # put dummy as placeholder
                if 'tgt_sizes' in buf_sample:
                    self.tgt_sizes.append(torch.tensor(buf_sample['tgt_sizes'], dtype=torch.int32))
                else:
                    self.tgt_sizes.append(torch.tensor([0], dtype=torch.int32)) # put dummy as placeholder
                    
                if 'reference_audio' in buf_sample:
                    self.reference_audio.append(buf_sample['reference_audio'])

                del self.buffer[buf_key]
                _append = True
                break
        return _append

    def validate_sample(self, key, sample):
        """Check admission before a caller removes an already packed batch."""
        if os.environ.get("OMNI_DATALOADER") != "1":
            return
        if sample is None:
            return
        # Reject a sample that can never fit before it occupies the packing cache.
        # Do not truncate multimodal spans or silently consume its progress receipt.
        sample_length = len(sample['input_ids'][0])
        image_count = sum(len(image) > 0 for image in sample['pixel_values'])
        if sample_length > self.total_max_length or image_count > self.max_images:
            raise ValueError(
                f"sample {key} exceeds packing capacity: "
                f"tokens={sample_length}/{self.total_max_length}, "
                f"images={image_count}/{self.max_images}"
            )

    def put(self, key, sample):
        self.validate_sample(key, sample)
        if sample is None:
            return
        if self.should_pop:
            print(f'Put sample failure, You Should pop first')
            return

        if len(self.buffer) < self.ncache:
            self.buffer[key] = sample

        _append = self.append_cache()

        if not _append and len(self.buffer) == self.ncache:
            self.should_pop = True

        elif self.force_batch and len(self.input_ids) == self.batch_size:
            self.should_pop = True
        else:
            self.should_pop = False

    def pop(self):
        
        # print("debugpy breakpoint")
        # import debugpy
        # debugpy.breakpoint()
        
        # Data-only CPU integer fields can be assembled without per-span tensor ops.
        use_omni = os.environ.get("OMNI_DATALOADER") == "1"
        numpy_tokens = use_omni and bool(self.input_ids) and all(
            str(value.device).split(":")[0] == "cpu"
            and value.dtype in (torch.int32, torch.int64)
            and not value.requires_grad
            for value in self.input_ids + self.target
        )
        f_input_ids = (np.zeros(self.total_max_length, dtype=np.int32)
                       if numpy_tokens else torch.zeros(self.total_max_length, dtype=torch.int32))
        #f_context = torch.zeros(self.total_max_length, dtype=torch.int8)
        # [data-audio migration] 原为 `torch.full((N,), -100, dtype=torch.int32)`。
        # msadapter 下 torch.full 走 mindspore 的 FillScalar 算子，在数据进程里报
        # `RuntimeError: The kernel FillScalar unregistered.`（同一函数里的 torch.zeros
        # 却正常——缺的就是 FillScalar）。按 CLAUDE.md msadapter 红线表的通用原则，
        # 改用 numpy 构造再 from_numpy：纯 CPU、无算子依赖、数值/dtype 完全等价。
        f_tgt = np.full((self.total_max_length,), -100, dtype=np.int32)
        if not numpy_tokens:
            f_tgt = torch.from_numpy(f_tgt)
        f_spans = (np.zeros(self.total_max_length, dtype=np.int32)
                         if numpy_tokens else torch.zeros(self.total_max_length, dtype=torch.int32))
        f_position_ids = (np.zeros(self.total_max_length, dtype=np.int32)
                         if numpy_tokens else torch.zeros(self.total_max_length, dtype=torch.int32))
        
        while True:
            if len(self.input_ids) > 0:
                break
            else:
                print("unpad collator: waiting 1s for data")
                time.sleep(1)

        sample_cnt = len(self.input_ids)
        # [data-audio migration] 原为 `torch.concatenate(..., axis=0)`。
        # 真 torch 的 torch.concatenate 是 numpy 兼容别名，同时接受 axis= 和 dim=；
        # msadapter 的实现**只认 dim=**，传 axis= 直接
        # `TypeError: concatenate() got an unexpected keyword argument 'axis'`。
        # 危害极隐蔽：异常发生在 collater.pop() 里，被 datapipe.process 捕获成
        # `process_fn error` 后**丢弃该 batch 继续取数** → 永远攒不出 batch，表现为
        # dataloader 一直消费样本却不产出（日志疯涨、无致命错误）。
        # 统一改用 torch.cat(..., dim=0)：两个后端都支持，语义完全等价。
        input_ids = (np.concatenate([value.detach().numpy() for value in self.input_ids])
                     if numpy_tokens else _cat_promote(self.input_ids))  # (instance_length, )
        #context = torch.cat(self.context, dim=0)  # (instance_length, )
        target = (np.concatenate([value.detach().numpy() for value in self.target])
                  if numpy_tokens else _cat_promote(self.target))  # (instance_length, )
        instance_length = input_ids.shape[0]

        f_input_ids[: instance_length] = input_ids
        #f_context[: instance_length] = context
        f_tgt[: instance_length] = target

        # [data-audio migration] 原为 `list(np.cumsum(...))`，元素是 **np.int64**。
        # msadapter 的张量切片只接受 `int / tensor / none`，用 np.int64 作切片边界报
        # `RuntimeError: Slice index type must be int, tensor or none.`（下面 353/354 行
        # 的 f_spans / f_position_ids 切片赋值命中）。与 CLAUDE.md 红线表里
        # vision_collator 的 `offset = int(_spans[i-1])` 完全同源——都是 np.cumsum 产物
        # 直接当索引用。在源头统一转成 python int，下游所有用法一并受益。
        _spans = [int(s) for s in np.cumsum([inp.shape[0] for inp in self.input_ids])]

        # cu_seqlens 和 max_seqlen 在 flash_attention cuda 时需要
        if _spans[-1] != self.total_max_length:
            cu_seqlens = np.array([0] + _spans + [self.total_max_length], dtype=np.int32)
        else:
            cu_seqlens = np.array([0] + _spans, dtype=np.int32)
        max_seqlen = int(np.max(cu_seqlens[1:] - cu_seqlens[:-1]))

        span_begin = 0
        for span_id, span_end in enumerate(_spans):
            f_spans[span_begin: span_end] = span_id
            # [data-audio migration] 原为 `torch.arange(span_end - span_begin)`。
            # msadapter 下报 `RuntimeError: The kernel Arange unregistered.`（与上面
            # torch.full → FillScalar 同类：数据进程里这些 kernel 未注册）。
            # 改用 numpy 构造；dtype 取 int32 与 f_position_ids 一致（原来是 int64
            # 赋值给 int32 张量走隐式转换，这里显式化，数值完全等价）。
            positions = np.arange(span_end - span_begin, dtype=np.int32)
            f_position_ids[span_begin:span_end] = (
                positions if numpy_tokens else torch.from_numpy(positions)
            )
            span_begin = span_end
            
        #for j in range(instance_length):
        #    idx = input_ids[j]
        #    if j > 1:
        #        if context[j] == 0:
        #            if idx != self.tokenizer.bos_id and input_ids[j - 1] != self.tokenizer.eos_id:
        #                f_tgt[j - 1] = idx
        #        if context[j] == 1 and context[j - 1] == 0:
        #            if idx != self.tokenizer.bos_id and input_ids[j - 1] != self.tokenizer.eos_id and idx != self.tokenizer.im_start_id:
        #                # and idx != item_builder.tokenizer.im_id_start_id
        #                if hasattr(self.tokenizer, 'eot_id'):
        #                    f_tgt[j - 1] = self.tokenizer.eot_id # for llama3
        #                else:
        #                    f_tgt[j - 1] = self.tokenizer.eos_id

        # max_audio_len = max(self.audio_feature_lens).item()
        audio_features = [i.T if isinstance(i, np.ndarray) else i.permute(1, 0)
                          for i in self.audio_features]
        if audio_features:
            # [data-audio migration] msadapter 红线：torch.nn.utils.rnn.pad_sequence
            # 走 numpy，拒绝 bfloat16。手写 pad（new_full + 切片拷贝）保留 dtype/device。
            # 原逻辑：pad_sequence(audio_features, batch_first=True, padding_value=0.0)
            #         .permute(0, 2, 1)  ——每个元素 shape [T_i, mel]，pad 到 [B, T_max, mel]
            #         再 permute 回 [B, mel, T_max]。
            _n = len(audio_features)
            _t_max = max(f.shape[0] for f in audio_features)
            _mel = audio_features[0].shape[1]
            # [data-audio migration 追加] 原为 `audio_features[0].new_full(..., 0.0)`，
            # 现报 `NotImplementedError: new_full method support Ascend only`：
            # APM 的 80-mel 改走 numpy（见 data_processors._force_numpy_fbank_under_msadapter）
            # 后，audio_features 变成 **CPU 张量**，而 msadapter 的 new_full 只实现了 Ascend。
            # padding value 恒为 0.0，故直接用 torch.zeros（该进程已验证可用——本函数
            # 上面的 f_input_ids/f_spans/f_position_ids 都是 torch.zeros），
            # dtype 显式跟随源张量，形状与语义与原实现完全一致。
            # CPU float32 data only: copy into one NumPy buffer instead of
            # dispatching a tensor slice update for every audio segment.
            # Preserve the original [B, T, mel] layout and final permute.
            _numpy_pad = use_omni and all(
                (isinstance(_f, np.ndarray) and _f.dtype == np.float32
                 and _f.ndim == 2 and _f.shape[1] == _mel)
                or (not isinstance(_f, np.ndarray)
                    and str(_f.device).split(":")[0] == "cpu"
                    and _f.dtype == torch.float32 and not _f.requires_grad
                    and _f.dim() == 2 and _f.shape[1] == _mel)
                for _f in audio_features
            )
            if _numpy_pad:
                _buffer = np.zeros((_n, _t_max, _mel), dtype=np.float32)
                for _i, _f in enumerate(audio_features):
                    _buffer[_i, :_f.shape[0], :] = _f if isinstance(_f, np.ndarray) else _f.detach().numpy()
                _padded = torch.from_numpy(_buffer)
            else:
                audio_features = [torch.from_numpy(f) if isinstance(f, np.ndarray) else f
                                  for f in audio_features]
                _padded = torch.zeros((_n, _t_max, _mel), dtype=audio_features[0].dtype)
                for _i, _f in enumerate(audio_features):
                    _padded[_i, : _f.shape[0], :] = _f
            all_audio_features = _padded.permute(0, 2, 1)
            if self.audio_feature_lens and all(isinstance(n, np.integer) for n in self.audio_feature_lens):
                all_audio_feature_lens = torch.from_numpy(np.asarray(self.audio_feature_lens))
            else:
                all_audio_feature_lens = torch.hstack(self.audio_feature_lens)
        else:
            all_audio_features = []
            all_audio_feature_lens = []


        audio_bounds = []
        tts_bounds = []
        spk_bounds = []
        image_bounds = []
        tgt_sizes = []
        tts_positions = []
        
        for i in range(sample_cnt):
            offset = _spans[i - 1] if i > 0 else 0
            if len(self.audio_bounds[i]) > 0:
                audio_bounds.append(self.audio_bounds[i] + offset)
            if len(self.tts_bounds[i]) > 0:
                tts_bounds.append(self.tts_bounds[i] + offset)
            
            # Shift local tts positions -> global positions
            if len(self.tts_positions[i]) > 0:
                tmp_list = []
                for tts_positions_ai_turn_i in self.tts_positions[i]:
                    tmp_list.append(tts_positions_ai_turn_i + offset) # offset is same for turns inside one sample
                tts_positions.extend(tmp_list) # 变成 1 条序列里的数据了，用 extend 而不是 append
            
            if len(self.spk_bounds[i]) > 0:
                spk_bounds.append(self.spk_bounds[i] + offset)
            # import pdb; pdb.set_trace()                
            if self.image_bounds[i].dim() == 2 and len(self.image_bounds[i]) > 0:
                image_bounds.append(self.image_bounds[i] + offset)
            if self.tgt_sizes[i].dim() == 2 and len(self.tgt_sizes[i]) > 0:
                tgt_sizes.append(self.tgt_sizes[i])

        if numpy_tokens:
            f_input_ids = torch.from_numpy(f_input_ids)
            f_tgt = torch.from_numpy(f_tgt)
            f_spans = torch.from_numpy(f_spans)
            f_position_ids = torch.from_numpy(f_position_ids)

        data = {}
        data['input_ids'] = f_input_ids.unsqueeze(0)
        #data['context'] = f_context.unsqueeze(0)

        data['spans'] = f_spans.unsqueeze(0)
        data['cu_seqlens'] = torch.from_numpy(cu_seqlens)
        data['max_seqlen'] = max_seqlen

        data['position_ids'] = f_position_ids.unsqueeze(0)
        data['target'] = f_tgt.unsqueeze(0)

        if os.environ.get("OMNI_DATALOADER") == "1":
            try:
                _seg_starts = [0] + [int(s) for s in _spans[:-1]]
                _seg_ends = [int(s) for s in _spans]
                _counts = []
                _target_array = np.asarray(f_tgt)
                for _a, _b in zip(_seg_starts, _seg_ends):
                    _lt = int((_target_array[_a:_b] != -100).sum())
                    _counts.append({"et": int(_b - _a), "lt": _lt})
                data['qwen35_sample_token_counts'] = _counts
                data['qwen35_sample_token_counts_per_sample'] = _counts
                data['loss_token_count'] = int(sum(_c['lt'] for _c in _counts))
                data['real_token_count'] = int(instance_length)
                data['padded_token_count'] = int(self.total_max_length)
            except Exception:
                pass

        data['audio_features'] = all_audio_features
        data['audio_feature_lens'] = [all_audio_feature_lens]

        data['tts_input_ids_varlen'] = [self.tts_input_ids_varlen]
        data['tts_input_features_varlen'] = [self.tts_input_features_varlen]
        data['streaming_tts_text_masks'] = [self.streaming_tts_text_masks]
        
        data['tts_positions'] = [tts_positions] # batch=1
        data['tts_split_times'] = [self.tts_split_times]
        data['is_first_turn'] = [self.is_first_turn]
        data['tts_split_lens'] = [self.tts_split_lens]

        data['pixel_values'] = [self.pixel_values]

        data['raw_data'] = self.raw_datas
        data['source'] = self.sources
        data['keys'] = self.keys
        
        data['reference_audio'] = self.reference_audio

        if audio_bounds:
            data['audio_bounds'] = [torch.vstack(audio_bounds)]
        else:
            data['audio_bounds'] = [[]]

        if tts_bounds:
            data['tts_bounds'] = [torch.vstack(tts_bounds)]
        else:
            data['tts_bounds'] = [[]]

        if spk_bounds:
            data['spk_bounds'] = [torch.vstack(spk_bounds)]
        else:
            data['spk_bounds'] = [[]]

        if image_bounds:
            data['image_bound'] = [torch.vstack(image_bounds)]
        else:
            data['image_bound'] = [[]]

        if tgt_sizes:
            data['tgt_sizes'] = [torch.vstack(tgt_sizes)]
        else:
            data['tgt_sizes'] = [[]]

        
        # if self.insert_listen_speak: # for audio data
        #    self.modify_target(data, type="normal")

        # if self.insert_LS:
            # self.modify_target(data, type="normal")
        

        # print("** f_input_ids", f_input_ids.shape)
        # # print("** f_tgt", f_tgt.shape)
        # # print("** f_spans", f_spans.shape)
        # # print("** f_position_ids", f_position_ids.shape)
        # print("** f_audio_features", len(all_audio_features))
        # print("** f_audio_feature_lens", all_audio_feature_lens.shape)
        # # print("** f_tts_input_ids_varlen", self.tts_input_ids_varlen.shape)
        # print("** f_tts_input_features_varlen", data['tts_input_features_varlen'].__len__())
        # # print("** f_streaming_tts_text_masks", self.streaming_tts_text_masks.shape)
        

        self.clean()

        return data
    
    def modify_target(self, data, type="asr"):
        # 单ASR情况：<audio_end>后面是<|im_end|>的话就是speak 否则是listen
        # 对话情况：<audio_end>后面是<|im_end|> 再隔一个是assistant的话就是speak 否则是listen
        audio_end_mask = data['input_ids'] == self.audio_end_id
        target = data['target']
        im_end_mask = data['input_ids'] == self.im_end_id
        asr_speak_mask = audio_end_mask.new_zeros(audio_end_mask.shape, dtype=torch.bool)
        asr_speak_mask[:, :-1] = im_end_mask[:, 1:] & audio_end_mask[:, :-1]

        if type == 'asr':
            target[audio_end_mask] = self.listen_id
            target[asr_speak_mask] = self.speak_id
            data["target"] = target

        else:
            assistant_mask = data['input_ids'] == self.assistant_id
            conversation_speak_mask = audio_end_mask.new_zeros(audio_end_mask.shape, dtype=torch.bool)
            conversation_speak_mask[:, :-3] = assistant_mask[:, 3:] & audio_end_mask[:, :-3]
            conversation_speak_mask = conversation_speak_mask & asr_speak_mask

            target[audio_end_mask] = self.listen_id
            target[conversation_speak_mask] = self.speak_id
            data["target"] = target


class UnpadAudioDataloader(Iterable):
    def __init__(self,
                 ds_names,
                 builder,
                 processor=None,
                 collator=None,
                 num_workers=2,
                 data_queue_size=1000,
                 state_dict_path=None,
                 resume_dir=None, # sstable 的 ckpt
                 rank=None,
                 world_size=None,
                 total_max_length=4096,
                 plan_strict=True,
                 dataloader_num_workers=16,
                 dataloader_chunk_size=8,
                 dataloader_prefetch_factor=4,
                 dataloader_prefetch_chunk_cnt=2,
                 dataloader_chunk_seed=None,
                 context=None,
                 audio_chunk_lenth=1,
                 dataloader_use_video=False,
                 mbdatasetcenter_path="./modelbest-audio-dataset/modelbest_audio_dataset/datasets/configs/thunlp/storage_setting.thunlp.yaml",
                 dataloader_sampler_type='weighted_sampler',
                 dataloader_do_datapipe_shuffle=True,
                 audio_fps=1,
                 audio_token_rate=10,
                 unit_duration=1.0,
                 fullctx_audio_token_rate=10.0,
                 video_frame_rate=None,
                 online_video_frame_step_sec=1.0,
                 weight_apply_multiply_row_count=False,
                 allow_empty_partition=False,
                 auto_adjust_weight_for_small_datasets=False,
                 clear_sampler_state=True,
                 vision_token_rate=64.0,
                 max_omni_simplex_duration=350.0,
                 max_omni_simplex_time_stretch_rate=1.6,
                 max_omni_simplex_step_sec=5.0,
                 audio_aug_prob_noise=0.6,
                 audio_aug_prob_reverb=0.5,
                 native_qwen35=False
                 ):
        self.ds_names = ds_names
        self.builder = builder
        self.processor = processor
        self.collator = collator
        self.num_workers = num_workers
        self.data_queue_size = data_queue_size
        self.dataloader_sampler_type = dataloader_sampler_type
        self.dataloader_do_datapipe_shuffle = dataloader_do_datapipe_shuffle
        # self.dataset_config = self.get_dataset_config(self.ds_names)
        self.total_max_length = total_max_length
        self.plan_strict = plan_strict
        
        self.dataloader_num_workers = 0 if _omni_reproducible() else dataloader_num_workers
        self.chunk_size = dataloader_chunk_size
        self.prefetch_factor = dataloader_prefetch_factor
        self.prefetch_chunk_cnt = dataloader_prefetch_chunk_cnt
        self.chunk_seed = dataloader_chunk_seed
        self.audio_chunk_lenth = audio_chunk_lenth
        self.audio_fps = audio_fps
        self.audio_token_rate = audio_token_rate
        self.unit_duration = unit_duration
        self.fullctx_audio_token_rate = fullctx_audio_token_rate
        self.video_frame_rate = video_frame_rate
        self.online_video_frame_step_sec = online_video_frame_step_sec
        self.dataloader_use_video = dataloader_use_video
        self.mbdatasetcenter_path = mbdatasetcenter_path
        self.weight_apply_multiply_row_count = weight_apply_multiply_row_count
        self.allow_empty_partition = allow_empty_partition
        self.auto_adjust_weight_for_small_datasets = auto_adjust_weight_for_small_datasets
        self.clear_sampler_state = clear_sampler_state
        self.vision_token_rate = vision_token_rate
        self.max_omni_simplex_duration = max_omni_simplex_duration
        self.max_omni_simplex_time_stretch_rate = max_omni_simplex_time_stretch_rate
        self.max_omni_simplex_step_sec = max_omni_simplex_step_sec
        self.audio_aug_prob_noise = audio_aug_prob_noise
        self.audio_aug_prob_reverb = audio_aug_prob_reverb
        self.native_qwen35 = bool(native_qwen35)
        self._qwen35_dangling_warned = False
        if rank is not None:
            self.rank = rank
            self.world_size = world_size
        else:
            self.rank, self.world_size = get_node_info() if get_node_info else (0, 1)

        logger.warning(f'init_dataloader : context={context} ')

        if context is None:
            # 通过环境变量控制 seed：
            # - MB_DATALOADER_SEED=<数字>：使用指定 seed
            # - MB_DATALOADER_RANDOM_SEED=1：使用时间戳随机 seed
            # - 都不设置：默认 seed=0（保持原有行为）
            seed_env = os.environ.get('MB_DATALOADER_SEED', '')
            random_seed_env = os.environ.get('MB_DATALOADER_RANDOM_SEED', '')
            if seed_env:
                dataloader_seed = int(seed_env)
                logger.info(f'[DataLoader] 使用固定 seed={dataloader_seed} (来自 MB_DATALOADER_SEED)')
            elif random_seed_env:
                dataloader_seed = int(time.time() * 1000) % (2**31)
                logger.info(f'[DataLoader] 使用时间戳 seed={dataloader_seed}，每次启动数据顺序随机')
            else:
                dataloader_seed = 0  # 默认行为不变
            self.context = DatasetContext(rank=self.rank, world_size=self.world_size, seed=dataloader_seed)
        else:
            self.context = context

        self._state_dict = {}
        self._epoch = 0
        # 记录 SingleSource_MBAudioDataset
        self.datasets = {}

        if state_dict_path:
            # self.resume(state_dict_path)
            self.load_state_dict(state_dict_path)
            logger.info(f'audio rank={self.rank} load state_dict={self._state_dict}')

        if resume_dir:
            logger.info(f'audio rank={self.rank} resume audio_datasets_ckpt from {resume_dir}')
            self.resume_dir = os.path.join(resume_dir, "audio_datasets_ckpt")
            self.context.dataset_checkpoint_path = self.resume_dir
        else:
            self.resume_dir = None


    def build_single_item_datapipe(self, ds_name, weight=1,cycle=True):
        if self._state_dict.get(ds_name, None):
            _, start = self._state_dict[ds_name]
        else:
            start = None
        if 'mb_data' not in ds_name:
            logger.info(f'build_single_item_datapipe ds_name={ds_name} start={start}')
            single_dataset = SingleSourceMBTableMessagesIterableDataset(
                ds_name = ds_name, 
                data_dir = register_data_path[ds_name](), 
                shuffle=False, 
                item_builder=None,
                llm_tokenizer=self.processor.llm_processor.tokenizer,
                rank=self.rank,
                world_size=self.world_size,
                start=start,
                total_max_length=self.total_max_length,
            )
        # elif 'mb_data_v1' in ds_name:
        #         single_dataset = SingleSource_MBAudioDataset(
        #             ds_name = ds_name,
        #             data_config_str=mb_data_config_registry[ds_name](),
        #             filter_config=mb_data_filter_config_registry[ds_name](),
        #             llm_tokenizer=self.processor.llm_processor.tokenizer,
        #             max_len=self.total_max_length,
        #             context=self.context,
        #             resume_dir=self.resume_dir
        #         )
            dataset_len = len(single_dataset)
        elif 'mb_data_v2' in ds_name:
            single_dataset = SingleSource_MBAudioDataset_v2(
                ds_name = ds_name,
                data_config_str=mb_data_config_registry_v2[ds_name](),
                filter_config=mb_data_filter_config_registry_v2[ds_name](),
                llm_tokenizer=self.processor.llm_processor.tokenizer,
                max_len=self.total_max_length,
                context=self.context,
                num_workers=self.dataloader_num_workers,
                chunk_size=self.chunk_size,
                prefetch_factor=self.prefetch_factor,
                prefetch_chunk_cnt=self.prefetch_chunk_cnt,
                audio_chunk_lenth=self.audio_chunk_lenth,
                use_video=self.dataloader_use_video,
                mbdatasetcenter_path=self.mbdatasetcenter_path,
                dataloader_sampler_type=self.dataloader_sampler_type,
            )
            dataset_len = len(single_dataset) / self.world_size
        elif 'mb_data_v3' in ds_name:
            single_dataset = SingleSource_MBAudioDataset_v3(
                ds_name = ds_name,
                data_config_str=mb_data_config_registry_v2[ds_name](),
                filter_config=mb_data_filter_config_registry_v2[ds_name](),
                llm_tokenizer=self.processor.llm_processor.tokenizer,
                max_len=self.total_max_length,
                context=self.context,
                num_workers=self.dataloader_num_workers,
                chunk_size=self.chunk_size,
                prefetch_factor=self.prefetch_factor,
                prefetch_chunk_cnt=self.prefetch_chunk_cnt,
                audio_chunk_lenth=self.audio_chunk_lenth,
                use_video=self.dataloader_use_video,
                mbdatasetcenter_path=self.mbdatasetcenter_path,
                dataloader_sampler_type=self.dataloader_sampler_type,
                audio_fps=self.audio_fps,
                audio_token_rate=self.audio_token_rate,
                unit_duration=self.unit_duration,
                fullctx_audio_token_rate=self.fullctx_audio_token_rate,
                video_frame_rate=self.video_frame_rate,
                online_video_frame_step_sec=self.online_video_frame_step_sec,
                weight_apply_multiply_row_count=self.weight_apply_multiply_row_count,
                allow_empty_partition=self.allow_empty_partition,
                auto_adjust_weight_for_small_datasets=self.auto_adjust_weight_for_small_datasets,
                clear_sampler_state=self.clear_sampler_state,
                vision_token_rate=self.vision_token_rate,
                max_omni_simplex_duration=self.max_omni_simplex_duration,
                max_omni_simplex_time_stretch_rate=self.max_omni_simplex_time_stretch_rate,
                max_omni_simplex_step_sec=self.max_omni_simplex_step_sec,
                audio_aug_prob_noise=self.audio_aug_prob_noise,
                audio_aug_prob_reverb=self.audio_aug_prob_reverb,
                chunk_seed=self.chunk_seed,
                native_qwen35=self.native_qwen35,
            )
            dataset_len = len(single_dataset) / self.world_size
        else:
            raise ValueError(f'ds_name={ds_name} not supported')
        # single_dataset = SingleSource_MBAudioDataset(
        #     ds_name = ds_name,
        #     data_config_str=mb_data_config_registry[ds_name](),
        #     filter_config=mb_data_filter_config_registry[ds_name](),
        #     llm_tokenizer=self.processor.llm_processor.tokenizer,
        #     max_len=self.total_max_length,
        #     context=self.context,
        #     num_workers=self.dataloader_num_workers,
        #     chunk_size=self.chunk_size,
        #     prefetch_factor=self.prefetch_factor,
        #     prefetch_chunk_cnt=self.prefetch_chunk_cnt,
        #     audio_chunk_lenth=self.audio_chunk_lenth,
        #     use_video=self.dataloader_use_video,
        # )


        self.datasets[ds_name] = single_dataset
        # datapipe = IterableWrapper(single_dataset, deepcopy=False).prefetch(1)
        datapipe = IterableWrapperIterDataPipe(single_dataset)
        datapipe = ItemBuilderDataPipe(datapipe, self.builder, ds_name)
        if cycle and not getattr(self.builder, "is_qwen35_native", False):
            datapipe = datapipe.cycle()
        elif cycle:
            logger.info(
                "Qwen3.5 native audio source uses SDK max_epoch replay; "
                "outer torchdata cycle is disabled for ds_name=%s",
                ds_name,
            )
        return datapipe, ds_name, dataset_len, weight


    def build_datapipe(self, build_in_thread=False):
        deterministic = _omni_reproducible()
        mux_seed = {"seed": self.context.seed} if deterministic else {}
        register_qwen35_materializer_in_this_process(
            self.builder, where="parent",
            packer_in_this_process=(int(self.dataloader_num_workers or 0) == 0))

        datapipe_weight = {}
        dsname_weight = {}
        if isinstance(self.ds_names, list) and not self.plan_strict:
            datapipe_weight = {}
            dsname_weight = {}

            with ThreadPoolExecutor(max_workers=1 if deterministic else len(self.ds_names)) as t:
                res = [t.submit(self.build_single_item_datapipe, i) for i in self.ds_names]
            
            for future in (res if deterministic else as_completed(res)):
                datapipe, ds_name, lens, weight = future.result()
                datapipe_weight[datapipe] = lens
                dsname_weight[ds_name] = lens
        elif isinstance(self.ds_names, list) and self.plan_strict:
            # 一共两部分，第一部分是非严格的，第二部分是严格的
            part1_ds = self.ds_names[0]
            strict_dict = self.ds_names[-1]
            with ThreadPoolExecutor(max_workers=1 if deterministic else len(part1_ds)) as t:
                res = [t.submit(self.build_single_item_datapipe, ds_name, weight,False) for ds_name, weight in part1_ds.items()]

            for future in (res if deterministic else as_completed(res)):
                datapipe, ds_name, lens, weight = future.result()
                datapipe_weight[datapipe] = lens * weight
                dsname_weight[ds_name] = lens * weight

        elif isinstance(self.ds_names, dict) and not self.plan_strict:
            with ThreadPoolExecutor(max_workers=1 if deterministic else len(self.ds_names)) as t:
                res = [t.submit(self.build_single_item_datapipe, ds_name, weight) for ds_name, weight in self.ds_names.items()]

            for future in (res if deterministic else as_completed(res)):
                datapipe, ds_name, lens, weight = future.result()
                datapipe_weight[datapipe] = lens * weight
                dsname_weight[ds_name] = lens * weight

        elif isinstance(self.ds_names, dict) and self.plan_strict:
            with ThreadPoolExecutor(max_workers=1 if deterministic else len(self.ds_names)) as t:
                res = [t.submit(self.build_single_item_datapipe, ds_name, weight) for ds_name, weight in self.ds_names.items()]

            for future in (res if deterministic else as_completed(res)):
                datapipe, ds_name, lens, weight = future.result()
                datapipe_weight[datapipe] = weight # absolute data ratio
                dsname_weight[ds_name] = lens

        else:
            datapipe = self.build_single_item_datapipe(self.ds_names)
        
        if isinstance(self.ds_names, list) and self.plan_strict:
            ordered_dsname_weight = {k: dsname_weight[k] for k in self.ds_names[0]}
            logger.info(f'Multiplexer={ordered_dsname_weight}')
            datapipe = SampleMultiplexer(pipes_to_weights_dict=datapipe_weight, **mux_seed)
            strict_dp_weight = {}
            dsname_weight = {}
            with ThreadPoolExecutor(max_workers=1 if deterministic else len(strict_dict)) as t:
                tasks = []
                for ds_name, ratio in strict_dict.items():
                    tasks.append(
                        t.submit(self.build_single_item_datapipe, ds_name, ratio, cycle=True)
                    )

                for future in (tasks if deterministic else as_completed(tasks)):
                    dp_strict, ds_name_, lens_, w_ = future.result()
                    strict_dp_weight[dp_strict] = w_  # absolute ratio
                    dsname_weight[ds_name_] = lens_
                    
            ordered_strict_dp_weight = {k: dsname_weight[k] for k in strict_dict}
            logger.info(f'Strict Multiplexer={ordered_strict_dp_weight}')

            dp_strict_final = SampleMultiplexer(pipes_to_weights_dict=strict_dp_weight, **mux_seed)
            datapipe = Concater([datapipe, dp_strict_final], self.collator, self.builder,
                                build_in_thread=build_in_thread)
        else:
            ordered_dsname_weight = {k: dsname_weight[k] for k in self.ds_names}
            logger.info(f'Multiplexer={ordered_dsname_weight}')
            total_weight = sum(datapipe_weight.values())
            logger.info(f'Total weight={total_weight}')
            datapipe = SampleMultiplexer(pipes_to_weights_dict=datapipe_weight, **mux_seed)

            if self.collator is not None:
                # [方案②-B] build_item + collate 合并进同一个 CPU worker（num_workers 必须锁死 1：
                # UnpadCollator 有状态 buffer，多 worker 会各持一份 fork 副本、打乱 pack 语义）
                unpad_processor = BuildThenCollate(self.builder, self.collator)
                unpad_buffer_size = int(os.environ.get("MINICPMO_UNPAD_PROCESS_BUFFER_SIZE", "20"))
                if build_in_thread and os.environ.get("OMNI_DATALOADER") == "1":
                    datapipe = datapipe.process_filter_none(processor=unpad_processor)
                else:
                    datapipe = datapipe.parallel_process(
                        buffer_size=unpad_buffer_size, processor=unpad_processor,
                        num_workers=0 if build_in_thread else 1,
                        num_threads=1 if build_in_thread else 0,
                    )
            else:
                # 载荷现在是 (key, data, ds_name) 3 元组，未经 build，下游无法消费 → 显式报错，别留静默陷阱
                raise ValueError("collator=None is not supported after build_item was moved into the worker")

        final_prefetch = 0 if deterministic else int(os.environ.get("MINICPMO_FINAL_PREFETCH", "20"))
        if self.dataloader_do_datapipe_shuffle:
            shuffle_buffer_size = int(os.environ.get("MINICPMO_SHUFFLE_BUFFER_SIZE", "100"))
            datapipe = datapipe.shuffle(buffer_size=shuffle_buffer_size)
            if deterministic:
                datapipe.set_seed(self.context.seed)
        if final_prefetch > 0:
            datapipe = datapipe.prefetch(final_prefetch)
        return datapipe


    def set_epoch(self, epoch):
        self._epoch = epoch
        if epoch > 0:
            self._state_dict = {}

    def update_state_dict(self, items):
        for item in items:
            ds_name = item[0]
            epoch = int(item[1])
            item_idx = int(item[2])
            if ds_name in self._state_dict:
                last_epoch, idx = self._state_dict[ds_name]
                if epoch > last_epoch or item_idx > idx:
                    self._state_dict[ds_name] = (epoch, item_idx)
            else:
                self._state_dict[ds_name] = (epoch, item_idx)

    def save(self, save_path):
        audio_save_path = os.path.join(save_path, "audio_datasets_ckpt")
        self.context.dataset_checkpoint_path = audio_save_path
        for ds_name, dataset in self.datasets.items():
            dataset.save()

    def save_state_dict(self, save_path):
        with open(save_path, 'wb') as f:
            pickle.dump(self.get_state_dict(), f)

    def get_state_dict(self):
        return {}

    def load_state_dict(self, save_path):
        with open(save_path, 'rb') as f:
            state_dict = pickle.load(f)
        self._state_dict = state_dict

    def prepare_trainer_consumed(self, tokens):
        feeder = getattr(self, '_progress_feeder', None)
        if feeder is not None and feeder.progress is not None:
            return feeder.progress.call('prepare_trainer_consumed', tokens)
        """把一批 token 路由到属主数据集并校验，**不改任何游标**（tiny `:2092`）。"""
        normalized = [str(token) for token in tokens]
        if not normalized:
            return {"prepared": 0, "datasets": {}, "tokens": [], "routes": {}}
        if len(normalized) != len(set(normalized)):
            raise RuntimeError(
                "duplicate Qwen3.5 dataset progress token across one "
                "optimizer window"
            )
        routed = {}
        unknown = []
        for token in normalized:
            owners = [
                ds_name
                for ds_name, dataset in self.datasets.items()
                if callable(getattr(dataset, "owns_progress_token", None))
                and dataset.owns_progress_token(token)
            ]
            if len(owners) != 1:
                unknown.append(token)
                continue
            routed.setdefault(owners[0], []).append(token)
        if unknown:
            raise RuntimeError(
                "unknown Qwen3.5 optimizer dataset progress token(s) "
                f"during prepare: {unknown[:4]}"
            )
        prepared_routes = {}
        prepared = 0
        for ds_name, owned_tokens in routed.items():
            validated = self.datasets[ds_name].prepare_dataset_progress(owned_tokens)
            prepared_routes[ds_name] = list(validated)
            prepared += len(validated)
        if prepared != len(normalized):
            raise RuntimeError(
                "Qwen3.5 dataset progress prepare count mismatch: "
                f"{prepared} != {len(normalized)}"
            )
        return {
            "prepared": prepared,
            "datasets": {name: len(items) for name, items in prepared_routes.items()},
            "tokens": normalized,
            "routes": prepared_routes,
        }

    def commit_prepared_trainer_consumed(self, prepared):
        feeder = getattr(self, '_progress_feeder', None)
        if feeder is not None and feeder.progress is not None:
            return feeder.progress.call('commit_prepared_trainer_consumed', prepared)
        '全 rank 都 prepare 成功之后再统一提交（tiny `:2150`）。'
        if not isinstance(prepared, dict):
            raise RuntimeError("invalid Qwen3.5 prepared progress handle")
        routes = prepared.get("routes")
        if not isinstance(routes, dict):
            raise RuntimeError("prepared progress handle lacks routes")
        reports = {}
        committed = 0
        for ds_name, owned_tokens in routes.items():
            dataset = self.datasets.get(ds_name)
            if dataset is None:
                raise RuntimeError(
                    f"prepared Qwen3.5 progress owner disappeared: {ds_name}"
                )
            dataset.prepare_dataset_progress(owned_tokens)
            count = dataset.commit_trainer_consumed(owned_tokens)
            reports[ds_name] = count
            committed += count
        expected = int(prepared.get("prepared", -1))
        if committed != expected:
            raise RuntimeError(
                "Qwen3.5 prepared progress commit count mismatch: "
                f"{committed} != {expected}"
            )
        return {"committed": committed, "datasets": reports}

    def commit_trainer_consumed(self, tokens):
        """单机/兼容入口；native trainer 应当走上面的两阶段 API（tiny `:2182`）。"""
        return self.commit_prepared_trainer_consumed(
            self.prepare_trainer_consumed(tokens)
        )

    def commit_filtered(self, token):
        """把一张确定性过滤收据路由给属主（G063/G064 的入口）。"""
        for dataset in self.datasets.values():
            if callable(getattr(dataset, "owns_progress_token", None)) and \
                    dataset.owns_progress_token(token):
                return dataset.commit_filtered(token)
        raise RuntimeError(
            f"unknown Qwen3.5 dataset progress token during filtered commit: {token}"
        )

    def progress_snapshot(self):
        feeder = getattr(self, '_progress_feeder', None)
        if feeder is not None and feeder.progress is not None:
            return feeder.progress.call('progress_snapshot')
        """聚合各数据源的收据快照（tiny `:2188`）。判据①读的就是它。"""
        return {
            "datasets": [
                dataset.progress_snapshot()
                for dataset in self.datasets.values()
                if hasattr(dataset, "progress_snapshot")
                and getattr(dataset, "_qwen35_deferred_progress", False)
            ],
            "packing": {
                "force_batch": bool(getattr(self.collator, "force_batch", False)),
                "batch_size": getattr(self.collator, "batch_size", None),
                "buffered_samples": len(getattr(self.collator, "buffer", ()) or ()),
            },
        }

    def _qwen35_report_dangling_receipts(self, keys):
        ': 「keys 非空 + issued>0 + tokens 为空」= 收据静默悬空的确切特征。'
        probes = []
        for name, dataset in self.datasets.items():
            fn = getattr(dataset, "progress_dangling_probe", None)
            if callable(fn):
                probes.append((name, fn(limit=3)))
        issued = sum(int(p["issued"]) for _n, p in probes)
        if issued <= 0:
            return False
        try:
            from multimodal_common.utils.drop_stats import record_event as _rec
            _rec("qwen35_dataset_progress_receipts_dangling",
                 "keys_nonempty_issued_nonzero_tokens_empty")
        except Exception:
            pass
        if not self._qwen35_dangling_warned:
            self._qwen35_dangling_warned = True
            logger.warning(
                "[G141] 收据静默悬空：batch 带回 %d 个 key，账本已发 %d 张收据，"
                "但 tokens_for_keys 返回 0 ⇒ 游标永不推进、checkpoint 存不下进度。"
                " batch_key_sample=%r  ledger_probe=%r"
                " ｜ 两组 key 格式相同而值不同 ⇒ 两本账（fork 子进程那本才是 batch 来源）；"
                "格式不同 ⇒ key 契约破了。设 MINICPMO_STRICT_DATASET_PROGRESS=1 可升级为报错。",
                len(keys), issued, [str(k) for k in list(keys)[:3]], probes)
        if os.environ.get("MINICPMO_STRICT_DATASET_PROGRESS", "0") not in ("0", "", "false", "False", "FALSE"):
            raise RuntimeError(
                "[G141] 收据静默悬空（MINICPMO_STRICT_DATASET_PROGRESS 已开）："
                "keys=%d issued=%d tokens=0 batch_key_sample=%r ledger_probe=%r"
                % (len(keys), issued, [str(k) for k in list(keys)[:3]], probes))
        return True
    def _qwen35_tokens_for_batch_keys(self, keys):
        """把 batch 的 data['keys'] 翻成 token 列表（见账本模块 docstring 第三节）。"""
        normalized_keys = [
            QWEN35_PROGRESS_KEY_SEP.join(
                str(key).split(QWEN35_PROGRESS_KEY_SEP)[:QWEN35_PROGRESS_KEY_FIELDS])
            for key in keys
        ]
        tokens = []
        for dataset in self.datasets.values():
            fn = getattr(dataset, "progress_tokens_for_keys", None)
            if callable(fn):
                tokens.extend(fn(normalized_keys))
        return tokens

    def save_dataset_checkpoint(self, target):
        feeder = getattr(self, '_progress_feeder', None)
        if feeder is not None and feeder.progress is not None:
            return feeder.progress.call('save_dataset_checkpoint', target)
        previous = self.context.dataset_checkpoint_path
        self.context.dataset_checkpoint_path = target
        try:
            os.makedirs(target, exist_ok=True)
            for dataset in self.datasets.values():
                dataset.save()
        finally:
            self.context.dataset_checkpoint_path = previous
        return len(self.datasets)

    def __iter__(self):
        from mindspeed_mm.data.minicpm_o.cpu_feeder import CPUFeederIterator, needs_cpu_feeder
        if getattr(self.builder, "use_qwen_omni_tokens", False) and needs_cpu_feeder():
            # Build the lazy audio pipeline in the CPU child, with one stateful
            # build/collate thread instead of a nested worker fork.
            self._progress_feeder = None
            feeder = CPUFeederIterator(lambda: self._iter_batches(build_in_thread=True),
                                       progress_owner=self if self.native_qwen35 else None)
            self._progress_feeder = feeder
            return feeder
        return self._iter_batches()

    def _iter_batches(self, build_in_thread=False):
        datapipe = self.build_datapipe(build_in_thread=build_in_thread)
        logger.info(f'rank={self.rank}/{self.world_size} build datapipe success')
        for data in datapipe:
            if os.environ.get('OMNI_DATALOADER') == '1' and isinstance(data, dict) and data.get('_qwen35_worker_error'):
                raise RuntimeError('Native audio worker failed: ' + data['_qwen35_worker_error'])
            if isinstance(data, dict) and 'keys' in data:
                keys = data['keys']
                items = [key.split('###')[:3] for key in keys]
                # self.update_state_dict(items)
                if self.native_qwen35:
                    _qwen35_tokens = self._qwen35_tokens_for_batch_keys(keys)
                    data[QWEN35_DATASET_COMMIT_TOKENS_FIELD] = _qwen35_tokens
                    if keys and not _qwen35_tokens:
                        self._qwen35_report_dangling_receipts(keys)
            if os.environ.get('OMNI_DATALOADER') == '1' and isinstance(data, dict):
                _drops = data.pop(WORKER_DROPS_FIELD, None)
                if _drops and self.native_qwen35:
                    for _rec in _drops:
                        self.commit_filtered(_rec["token"])
            if os.environ.get('OMNI_DATALOADER') == '1' and isinstance(data, dict) and data.get('_qwen35_control') == 'filtered':
                continue
            yield  data
