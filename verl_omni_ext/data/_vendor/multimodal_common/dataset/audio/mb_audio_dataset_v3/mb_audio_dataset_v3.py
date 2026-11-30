from __future__ import annotations
import hashlib
import os
import sys
import torch.utils.data as torch_data
import random

import numpy as np

from multimodal_common.utils.logger import init_logger
from modelbest_audio_dataset.core.dataloader import construct_dataloader
from modelbest_audio_dataset.modelbest_sdk_toolkits import DatasetContext
from modelbest_audio_dataset.core.shared import MBDatasetCenter

# NOTE: original `single_column_datasets.audio_turn_based` group has been removed for
# distribution. The exported sstable read-back path uses `train_unit_storage.ExportedTrainUnitGroup`
# instead (registered via the EXPORT_BOOTSTRAP=1 hook in sitecustomize.py).

# Import from the v3 refactored files
from multimodal_common.dataset.audio.mb_audio_dataset_v3.packer import CustomAudioPackerV3
from multimodal_common.dataset.audio.sdk_private_random_chunks import (
    install_private_random_chunks,
)
from multimodal_common.dataset.audio.qwen35_dataset_progress import (
    Qwen35DatasetProgressLedger,
)
from multimodal_common.dataset.audio.mb_audio_dataset_v3.processors import *
from modelbest_audio_dataset.utils.audio import get_audio_duration
from multimodal_common.dataset.audio.mb_audio_dataset_v2.mb_audio_data_register_v2 import TrainUnitFilterConfig, DEFAULT_TRAIN_UNIT_FILTER_CONFIG
from multimodal_common.dataset.audio.mb_audio_dataset_v2.mb_audio_dataset_v2 import bokai_visualize

logger = init_logger()

class SingleSource_MBAudioDataset_v3(torch_data.IterableDataset):
    def __init__(self, 
                    ds_name: str, 
                    data_config_str = "", 
                    llm_tokenizer = None,
                    max_len = 4096,
                    filter_config = None, 
                    context = DatasetContext(),
                    num_workers=16,
                    chunk_size=8,
                    prefetch_factor=4,
                    prefetch_chunk_cnt=2,
                    audio_chunk_lenth=0.2,
                    use_video=False,
                    mbdatasetcenter_path = "./modelbest-audio-dataset/modelbest_audio_dataset/datasets/configs/thunlp/storage_setting.thunlp.yaml",
                    resume_dir = None,
                    dataloader_sampler_type='weighted_sampler',
                    audio_fps=1,
                    audio_token_rate=10,
                    weight_apply_multiply_row_count=False,
                    allow_empty_partition=False,
                    auto_adjust_weight_for_small_datasets=False,
                    clear_sampler_state=True,
                    vision_token_rate=64.0,
                    max_omni_simplex_duration=350.0,
                    max_omni_simplex_time_stretch_rate=1.6,
                    max_omni_simplex_step_sec=5.0,
                    unit_duration=1.0,
                    fullctx_audio_token_rate=10.0,
                    video_frame_rate=None,
                    online_video_frame_step_sec=1.0,
                    audio_aug_prob_noise=0.6,
                    audio_aug_prob_reverb=0.5,
                    chunk_seed=None,
                    native_qwen35=False
                    ) -> None:
        MBDatasetCenter.load_storage_setting(mbdatasetcenter_path)
        self.ds_name = ds_name
        self.context = context
        self.epoch = 0
        registered_data_config_str = data_config_str.get("registered", "")
        logger.info(f"registered_data_config_str: {registered_data_config_str}")

        if isinstance(filter_config, TrainUnitFilterConfig):
            asr_audio_segment_config = filter_config.asr_audio_segment_config
            asr_audio_segment_filter_config = filter_config.asr_audio_segment_filter_config

            dialect_audio_segment_config = filter_config.dialect_audio_segment_config
            dialect_audio_segment_filter_config = filter_config.dialect_audio_segment_filter_config

            tts_iter_config = filter_config.tts_iter_config

            segmented_conv_ctc_filter_config = filter_config.segmented_conv_ctc_filter_config
            segmented_conv_filter_config = filter_config.segmented_conv_filter_config

            omni_duplex_streaming_conv_filter_config = filter_config.omni_duplex_streaming_conv_filter_config

            audio_turn_based_to_mm_conv_iter_config = filter_config.audio_turn_based_to_mm_conv_config
        else:
            raise ValueError(f"filter_config 类型错误: {type(filter_config)}")

        if num_workers == 0: # 0表示不使用多进程加载数据, debug时可以设置为0，这样就能用pdb或者IPython调试了
            prefetch_factor = None
            
        if os.environ.get("OMNI_DATALOADER") == "1":
            install_private_random_chunks()

        self.dataloader = construct_dataloader(
            packer_kclass=CustomAudioPackerV3,
            dataset_info_yaml_path=registered_data_config_str,
            dataset_context=context,
            max_len=max_len,  # 这里透传到packer中，以按自定义需求构建batch
            my_custom_param="my_custom_param",  # 这里透传到packer中，以按自定义需求构建batch,
            llm_tokenizer=llm_tokenizer,
            num_workers=num_workers,
            chunk_size=chunk_size,
            prefetch_factor=prefetch_factor,
            prefetch_chunk_cnt=prefetch_chunk_cnt,
            audio_chunk_lenth=audio_chunk_lenth,
            use_video=use_video,
            asr_audio_segment_config=asr_audio_segment_config,
            asr_audio_segment_filter_config=asr_audio_segment_filter_config,
            dialect_audio_segment_config=dialect_audio_segment_config,
            dialect_audio_segment_filter_config=dialect_audio_segment_filter_config,
            tts_iter_config=tts_iter_config,
            segmented_conv_ctc_filter_config=segmented_conv_ctc_filter_config,
            segmented_conv_filter_config=segmented_conv_filter_config,
            omni_duplex_streaming_conv_filter_config=omni_duplex_streaming_conv_filter_config,
            audio_turn_based_to_mm_conv_iter_config=audio_turn_based_to_mm_conv_iter_config,
            clear_sampler_state=clear_sampler_state,
            sampler_type=dataloader_sampler_type,
            audio_fps=audio_fps,
            audio_token_rate=audio_token_rate,
            weight_apply_multiply_row_count=weight_apply_multiply_row_count,
            allow_empty_partition=allow_empty_partition,
            auto_adjust_weight_for_small_datasets=auto_adjust_weight_for_small_datasets,
            vision_token_rate=vision_token_rate,
            max_omni_simplex_duration=max_omni_simplex_duration,
            max_omni_simplex_time_stretch_rate=max_omni_simplex_time_stretch_rate,
            max_omni_simplex_step_sec=max_omni_simplex_step_sec,
            unit_duration=unit_duration,
            fullctx_audio_token_rate=fullctx_audio_token_rate,
            video_frame_rate=video_frame_rate,
            online_video_frame_step_sec=online_video_frame_step_sec,
            audio_aug_prob_noise=audio_aug_prob_noise,
            audio_aug_prob_reverb=audio_aug_prob_reverb,
            chunk_seed=chunk_seed,
        )

        self.dataset_len = len(self.dataloader.weighted_dataset)

        self._qwen35_deferred_progress = bool(native_qwen35)
        self._qwen35_progress = Qwen35DatasetProgressLedger(
            dataset_name=ds_name,
            rank=int(getattr(context, "rank", 0) or 0),
            advance_cursor=(
                lambda indexes, last_sample: self.dataloader.update(indexes, last_sample)
            ),
            enabled=self._qwen35_deferred_progress,
        )

        if hasattr(self.context, 'dataset_checkpoint_path') and self.context.dataset_checkpoint_path is not None:
            self.resume()

    def __len__(self):
        return self.dataset_len
    
    def _sdk_worker_base_seed(self):
        '本次迭代要给 SDK DataLoader worker 用的 base seed。'
        raw = os.environ.get("MB_DATALOADER_SEED", "0").strip() or "0"
        try:
            base = int(raw)
        except ValueError:
            raise RuntimeError(
                "[SDK-seed] MB_DATALOADER_SEED 必须是整数，实得 %r" % (raw,))
        material = "omni4b.sdk-dataloader-base-seed.v1|%d|%d|%s|%d" % (
            base, int(getattr(self.context, "rank", 0) or 0), self.ds_name,
            int(getattr(self, "epoch", 0) or 0))
        return int.from_bytes(
            hashlib.sha256(material.encode("utf-8")).digest()[:4], "big")

    def _sdk_iter_with_controlled_worker_seed(self):
        """建 SDK 迭代器，期间把 np.random 摆到受控状态，事后**原样还原**。"""
        if os.environ.get("OMNI_DATALOADER") != "1":
            return iter(self.dataloader)
        state = np.random.get_state()
        np.random.seed(self._sdk_worker_base_seed())
        try:
            return iter(self.dataloader)
        finally:
            np.random.set_state(state)

    def __iter__(self):
        index = 0
        dataset_progress_dict = {}
        warned_msg_dict = {}
        dataset_name_dict = {}
        logger.info(f"{self.context} start in {self.ds_name} {self.dataloader.progress([self.dataloader.checkpoint()])}")        
        for data in self._sdk_iter_with_controlled_worker_seed():
            # print(f"--------------------processing-------------------")
            if len(data[0]) == 0:
                if random.random() < 0.001:
                    logger.warning(f"rank={self.context.rank} empty data: {data}")
                continue
            if not self._qwen35_deferred_progress:
                self.dataloader.update(data[1]['sample_idx']['indexes'], data[1]['sample_idx']['last_sample'])
            # 诊断埋点（默认关）：MINICPMO_AUDIO_UPDATE_TRACE=<文件前缀> 时记录每次
            # update 的 chunk 归属与样本下标。用于验证「chunk 是否被整块计入 done，
            # 而与实际流到 collator 的样本数无关」
            _upd_trace = os.environ.get("MINICPMO_AUDIO_UPDATE_TRACE", "")
            if _upd_trace:
                try:
                    _idx = data[1]['sample_idx']['indexes']
                    with open(f"{_upd_trace}.rank{self.context.rank}.txt", "a") as _f:
                        for _chunk, _d in _idx:
                            _f.write(f"chunk={_chunk} n_idx={len(_d)} idx={sorted(_d.keys())}\n")
                except Exception as _e:  # noqa: BLE001 —— 诊断代码绝不能影响训练
                    print(f"[minicpm-o][audio][update_trace] WARN "
                          f"{type(_e).__name__}: {_e}", flush=True)
            index_dict = list(data[1]['sample_idx']['indexes'][0][1].keys())[0]
            dataset_info_name = data[1]['sample_idx']['dataset_info_name']

            
            if dataset_info_name not in dataset_name_dict:
                # dataset_name_dict[dataset_info_name] = '_'.join(dataset_info_name.split('_')[-5:-2])
                dataset_name_dict[dataset_info_name] = dataset_info_name

            if dataset_info_name not in dataset_progress_dict:
                dataset_progress_dict[dataset_info_name] = index_dict.epoch
                # logger.info(f"rank={self.context.rank} 📊 ==== DATASET: {dataset_name_dict[dataset_info_name]} | EPOCH: {index_dict.epoch} has been initialized ====")
            elif dataset_progress_dict[dataset_info_name] < index_dict.epoch:
                logger.info(f"rank={self.context.rank} 📊 ==== DATASET: {dataset_name_dict[dataset_info_name]} | EPOCH: {index_dict.epoch} has been updated ====")
                dataset_progress_dict[dataset_info_name] = index_dict.epoch
            elif dataset_progress_dict[dataset_info_name] > index_dict.epoch:
                msg = f"rank={self.context.rank} 📊 ===== DATASET: {dataset_name_dict[dataset_info_name]} | EPOCH: {index_dict.epoch} has been updated to {dataset_progress_dict[dataset_info_name]} ===="
                if msg not in warned_msg_dict:
                    logger.warning(msg)
                    warned_msg_dict[msg] = True

            # if random.random() < 0.001:            
            #     try:
            #         bokai_visualize(data[0])
            #     except Exception as e:
            #         logger.warning(f"visualize error: {e}")

            _progress_key = f'{dataset_info_name}###{index_dict.epoch}###{index}'
            if self._qwen35_deferred_progress:
                self._qwen35_progress.issue(data[1]['sample_idx'], key=_progress_key)
            yield (_progress_key, [data])
            index += 1
        self.epoch += 1
        logger.info(f"{self.context} has finished epoch {self.epoch} in {self.ds_name}")

    def save(self):
        self.dataloader.save(self.ds_name)
        logger.info(f'Save AudioDataset {self.ds_name} ckpt to checkpoint_dir/{self.ds_name}')
    
    def resume(self):
        self.dataloader.resume(os.path.join(
            self.context.dataset_checkpoint_path,
            self.ds_name,
        ))
        logger.info(f'Load AudioDataset {self.ds_name} ckpt from checkpoint_dir/{self.ds_name}')
    
    def get_checkpoint(self):
        return self.dataloader.checkpoint()

    def issue_dataset_progress(self, sample_idx, key=None):
        """登记一张投机收据但不推进游标（tiny `:1393`）。"""
        return self._qwen35_progress.issue(sample_idx, key=key)

    def prepare_dataset_progress(self, tokens):
        """校验一组收据但不改游标（tiny `:1845`）。"""
        return self._qwen35_progress.prepare(tokens)

    def commit_trainer_consumed(self, tokens):
        """样本真正进了 optimizer（tiny `:1872`）。"""
        return self._qwen35_progress.commit_trainer_consumed(tokens)

    def owns_progress_token(self, token):
        """token 是否属于本数据源（tiny `:1878`）。loader 靠它路由。"""
        return self._qwen35_progress.owns(token)

    def has_pending_progress_token(self, token):
        """tiny `:1881`。"""
        return self._qwen35_progress.has_pending(token)

    def commit_filtered(self, token):
        '样本被确定性过滤（tiny `:1885`）—— 与 optimizer 一样推进游标。'
        return self._qwen35_progress.commit_filtered(token)

    def progress_snapshot(self):
        """tiny `:1891`。判据①读的就是这里的 issued / committed。"""
        return self._qwen35_progress.snapshot()

    def progress_tokens_for_keys(self, keys):
        """NPU 独有：把 batch 的 data['keys'] 翻成 token（见账本模块 docstring 第三节）。"""
        return self._qwen35_progress.tokens_for_keys(keys, claim=True)

    def progress_dangling_probe(self, *, limit=3):
        """G141：把账本的只读探针透出去，供 loader 侧判断收据是否静默悬空。"""
        return self._qwen35_progress.diag_dangling_probe(limit=limit)


if __name__ == "__main__":
    from transformers import AutoTokenizer
    from multimodal_common.dataset.audio.mb_audio_dataset_v2.mb_audio_data_register_v2 import (
        register_resource, 
        mb_data_config_registry_v2, 
        mb_data_filter_config_registry_v2
    )
    
    # 初始化tokenizer
    llm_tokenizer = AutoTokenizer.from_pretrained(
        '/datasets/zhihu-hdfs/user/tc_agi/xubokai/o2.8/Qwen2_5-7B-Instruct-omni-init-fix-Cosyvoice'
    )
    
    # 写死yaml路径
    yaml_path = sys.argv[1]
    # yaml_path = "modelbest-audio-dataset/modelbest_audio_dataset/datasets/configs/thunlp/group_by_dataset_group_iterator_and_name/mm_sstable/mm_sstable_iterator_textAlign/AudioQA-1M_filter.yaml"
    # yaml_path = '/user/cuijunbo/train/train_file/train_sft.yaml'
    logger.info(f"使用yaml路径: {yaml_path}")
    
    # 注册单个yaml文件
    test_dataset_id = "TestDataset.single_yaml"
    register_resource(
        resource_id=test_dataset_id,
        resource_paths_config=yaml_path,
        mode="mb_data_v3",  # 使用v3的注册模式
        filter_config=None  # 使用默认filter配置
    )
    
    # 获取注册的配置
    ds_name = f"{test_dataset_id}-mb_data_v3"
    dataset_config = mb_data_config_registry_v2[ds_name]()
    dataset_filter_config = mb_data_filter_config_registry_v2[ds_name]()
    
    logger.info(f"已注册数据集: {ds_name}")
    logger.info(f"数据集配置: {dataset_config}")
    
    # 创建数据集实例
    dataloader = SingleSource_MBAudioDataset_v3(
        ds_name=ds_name,
        data_config_str=dataset_config,
        llm_tokenizer=llm_tokenizer,
        max_len=4096,
        filter_config=dataset_filter_config,
        num_workers=1,  # 单进程方便调试
        chunk_size=1,
        prefetch_factor=1,
        prefetch_chunk_cnt=1,
    )
    
    # 遍历并打印结果
    for i, (dataset_id, data_list) in enumerate(dataloader):
        print(f'\nDataset ID: {dataset_id}')
        data = data_list[0][0]
        if isinstance(data, list) and 'role' in data[0]:  # conv
            for conv in data:
                print(f'role: {conv["role"]}')
                for content in conv['content']:
                    for k, v in content.items():
                        if k == 'audio_buffer':
                            print(
                                f'\taudio_buffer(duration): {get_audio_duration(v)}s')
                        elif k == 'type':
                            print(f'\ttype: {v}')
                        else:
                            print(f'\t{k}: {v}')

        if i > 8:
            break
