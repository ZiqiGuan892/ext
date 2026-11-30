from __future__ import annotations
import random
import sys
import os
from multimodal_common.dataset.audio.data_processors import *

class Register(dict):
    def __init__(self, *args, **kwargs):
        super(Register, self).__init__(*args, **kwargs)
        self._dict = {}

    def register(self, target):
        def add_register_item(keys, value):
            if not callable(value):
                raise Exception(
                    f"Register object must be callable! But receice:{value} is not callable!")

            if not isinstance(keys, list):
                keys = [keys]

            for key in keys:
                if key in self._dict:
                    print(
                        f"error: \033[33m{value.__name__} has been registered before, so we will overriden it\033[0m {key}")
                    exit()

                self[key] = value
            return value

        if callable(target):
            return add_register_item(target.__name__, target)
        else:
            return lambda x: add_register_item(target, x)

    def __call__(self, target):
        return self.register(target)

    def __setitem__(self, key, value):
        self._dict[key] = value

    def __getitem__(self, key):
        return self._dict[key]

    def __contains__(self, key):
        return key in self._dict

    def __str__(self):
        return str(self._dict)

    def keys(self):
        return self._dict.keys()

    def values(self):
        return self._dict.values()

    def items(self):
        return self._dict.items()

register_data_processor = Register()
register_data_path = Register()
registered_data_ids = []

def register_data_path_and_processor(data_id, data_dir, shard_start_id=None, shard_end_id=None, shard_id=None,
    total_shard=1, processor_funcs=None, mode="shards"):
    if not os.path.exists(data_dir):
        print(f"Warning: Data directory not found, skipping registration for data_id '{data_id}': {data_dir}")
    if mode == "shards":
        path_name = f"{data_id}-shards_{shard_start_id}_{shard_end_id}_{total_shard}"
    elif mode == "all":
        path_name = f"{data_id}-all_{shard_id}_{total_shard}"
    else:
        raise ValueError("mode 不能识别")
    
    @register_data_path(path_name)
    def data_path():
        
        return data_dir

    @register_data_processor(path_name)
    def data_processor(*args, **kwargs):
        chosen_processor = (
            random.choice(processor_funcs) if isinstance(processor_funcs, list) else processor_funcs
        )
        return chosen_processor(*args, **kwargs)

    registered_data_ids.append(path_name)
    
def bulk_register(data_id, data_dir, total_shard, shard_ranges, processor_funcs):
    """
    根据传入的 shard_ranges 为每个 shard 分配不同的 processor，并批量注册数据路径和处理器。

    参数：
    - data_id: 数据集的唯一标识符。
    - data_dir: 数据路径。
    - total_shard: 总的分片数量。
    - shard_ranges: 分片范围的字符串，如 '2/2/2/2/2'。
    - processor_funcs: 每个 shard 对应的处理器函数或列表。
    """
    ranges = [int(x) for x in shard_ranges.split('/')]
    start = 0

    if not isinstance(processor_funcs, list):
        processor_funcs = [processor_funcs] * len(ranges)
    if len(processor_funcs) != len(ranges):
        raise ValueError("processor_funcs 的长度必须与 shard_ranges 的长度一致")

    for r, processor_func in zip(ranges, processor_funcs):
        end = start + r
        register_data_path_and_processor(
            data_id=data_id,
            data_dir=data_dir,
            shard_start_id=start,
            shard_end_id=end,
            total_shard=total_shard,
            processor_funcs=processor_func,
            mode="shards"
        )
        start = end

def bulk_register_from_list(data_id, paths, processor_cls):
    """
    根据传入的路径列表批量注册，每个路径的编号由其索引 (idx) 决定。

    参数：
    - data_id: 数据集的唯一标识符。
    - paths: 包含路径的列表。
    - processor_cls: 用于处理的处理器类。
    """
    total_shard = len(paths)

    for idx, data_dir in enumerate(paths):
        register_data_path_and_processor(
            data_id=data_id,
            data_dir=data_dir,
            shard_id=idx + 1,  
            total_shard=total_shard,
            processor_funcs=processor_cls,
            mode="all"
        )

def print_registered_datasets():
    """按需打印所有已注册的数据集名称。"""
    print(f"Registered datasets: {registered_data_ids}")


if __name__ == '__main__':
    # from multimodal_common.dataset.audio.data_processors import MiniCPM3AudioTTSProcessorConfigurator
    # from multimodal_common.dataset.audio.aduio_itembuilder import MiniCPM3AudioItemBuilder
    # from multimodal_common.dataset.dataloader_audio import UnpadAudioDataloader, UnpadCollator
    # from multimodal_common.tokenizers.caterpillar_tokenizer import LlamaTokenizerFastWrapper
    
    import json
    print_registered_datasets()
    data_name_dict = {}
    for data_id in registered_data_ids:
        data_name_dict[data_id] = None
    
        
    with open('data_register_dict_v1.json', 'w') as f:
        json.dump(data_name_dict, f, indent=4)
    # sub_dataset_name = registered_data_ids

    # print("Loaded dataset:", sub_dataset_name)

    # processor_configurator = MiniCPM3AudioTTSProcessorConfigurator(
    #     llm_tokenizer_path="/datasets/zhihu-hdfs/user/tc_agi/multi_modal/user/chenjueming/models/minicpm3o/tokenzier_4b_init/",
    #     apm_processor_path="/datasets/zhihu-hdfs/user/tc_agi/cuiunbo/train/backbone/whisper_small_encoder",
    #     tts_text_tokenizer_path="/datasets/zhihu-hdfs/user/tc_agi/xubokai/ChatTTS/asset/tokenizer"
    # )
    # processor = processor_configurator.configure()
    # item_builder = MiniCPM3AudioItemBuilder(processor=processor, streaming=True)
    # tokenizer = LlamaTokenizerFastWrapper.from_pretrained('/datasets/zhihu-hdfs/user/tc_agi/multi_modal/user/chenjueming/models/minicpm3o/tokenzier_4b_init/')
    # collator = UnpadCollator(tokenizer, 4096, ncache=20, force_batch=False, batch_size=64)

    # dataloader = UnpadAudioDataloader(
    #     ds_names=sub_dataset_name,
    #     builder=item_builder,
    #     processor=processor,
    #     collator=collator,
    # )
    
            
    
            
        
