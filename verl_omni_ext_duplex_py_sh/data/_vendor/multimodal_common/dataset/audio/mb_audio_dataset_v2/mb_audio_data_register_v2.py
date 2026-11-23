from __future__ import annotations
import random
import sys
import os
import yaml
from multimodal_common.dataset.audio.data_processors import *
from multimodal_common.dataset.audio.mb_audio_dataset_v2.mb_audio_processor import ASR_PT_FILTER_CONFIG, ASR_SFT_FILTER_CONFIG
import json
from typing import Union, Dict, Any
from multimodal_common.dataset.audio.mb_audio_dataset_v2.mb_audio_processor import AudioSegmentFilterConfig, TrainUnitFilterConfig, DEFAULT_TRAIN_UNIT_FILTER_CONFIG


class ResourceRegistry(dict):
    def __init__(self, *args, **kwargs):
        super(ResourceRegistry, self).__init__(*args, **kwargs)
        self._store = {}

    def register(self, target):
        def register_item(names, handler):
            if not callable(handler):
                raise Exception(
                    f"Registry object must be callable! But received:{handler} is not callable!")

            if not isinstance(names, list):
                names = [names]

            for name in names:
                if name in self._store:
                    print(
                        f"error: \033[33m{handler.__name__} has been registered before, so we will overriden it\033[0m {name}")
                    exit()

                self[name] = handler
            return handler

        if callable(target):
            return register_item(target.__name__, target)
        else:
            return lambda x: register_item(target, x)

    def __call__(self, target):
        return self.register(target)

    def __setitem__(self, key, value):
        self._store[key] = value

    def __getitem__(self, key):
        return self._store[key]

    def __contains__(self, key):
        return key in self._store

    def __str__(self):
        return str(self._store)

    def keys(self):
        return self._store.keys()

    def values(self):
        return self._store.values()

    def items(self):
        return self._store.items()

mb_data_config_registry_v2 = ResourceRegistry()
mb_data_filter_config_registry_v2 = ResourceRegistry()
registered_resources = []

def load_filter_config_from_json(json_path: str) -> TrainUnitFilterConfig:
    """
    Load filter configuration from a JSON file.
    
    Args:
        json_path (str): Path to the JSON configuration file
        
    Returns:
        AudioSegmentFilterConfig: Configured filter object
    """
    with open(json_path, 'r', encoding='utf-8') as f:
        config_dict = json.load(f)
    
    return TrainUnitFilterConfig(**config_dict)

def preprocess_yaml(original_yaml_path):
    """
    预处理yaml文件，根据tone_mapping.json自动补充或验证数据集的usage字段
    
    处理逻辑：
    1. 读取原始yaml文件和tone_mapping.json映射文件
    2. 对每个数据集根据tone_mapping中的配置处理usage字段：
       - 如果tone值唯一（长度=1）：确保该值存在于usage中，不存在则添加到开头
       - 如果tone值多选（长度>1）：验证至少有一个值存在，否则报错
       - 如果数据集不在mapping中：保持原样不修改
    3. 生成包含修改后内容的临时yaml文件
    
    Args:
        original_yaml_path: 原始yaml文件路径
    
    Returns:
        str: 预处理后的临时yaml文件路径
    """
    import uuid
    
    # 创建临时目录
    temp_dir = "/tmp/mb_audio_temp"
    os.makedirs(temp_dir, exist_ok=True)
    
    # 生成临时yaml文件名，添加UUID确保唯一性
    original_name = os.path.basename(original_yaml_path)
    unique_id = uuid.uuid4().hex[:8]
    pid = os.getpid()
    temp_yaml_path = os.path.join(temp_dir, f"temp_{pid}_{unique_id}_{original_name}")
    
    # 读取原始yaml文件
    print(f'原始yaml路径: {original_yaml_path}')
    with open(original_yaml_path, 'r') as f:
        yaml_data = yaml.safe_load(f)
    
    try:
        with open('multimodal_common/dataset/audio/mb_audio_dataset_v3/tone_mapping.json', 'r') as f:
            tone_mapping = json.load(f)
    except FileNotFoundError:
        print(f"Warning: tone_mapping.json not found in {original_yaml_path}, using xubokai's tone_mapping.json")
        with open('/user/xubokai/minicpm-o/multimodal_common/dataset/audio/mb_audio_dataset_v3/tone_mapping.json', 'r') as f:
            tone_mapping = json.load(f)
    
    # 修改所有数据集的usage字段
    modified_count = 0
    if 'registered_dataset_info_list' in yaml_data:
        if 'dataset_info_list' in yaml_data['registered_dataset_info_list']:
            for dataset in yaml_data['registered_dataset_info_list']['dataset_info_list']:
                dataset_name = dataset.get('dataset_name')
                if dataset_name and dataset_name in tone_mapping:
                    tone_values = tone_mapping[dataset_name]
                    
                    # 获取原始usage字段
                    original_usage = dataset.get('usage', '')
                    
                    # 转换为列表进行处理
                    if original_usage:
                        usage_list = [item.strip() for item in original_usage.split(',') if item.strip()]
                    else:
                        usage_list = []
                    
                    if len(tone_values) == 1:
                        # 长度为1：确保存在于usage中（原有的话不需要操作，没有的话补充到开头）
                        tone_value = tone_values[0]
                        if tone_value not in usage_list:
                            usage_list.insert(0, tone_value)
                            new_usage = ','.join(usage_list)
                            dataset['usage'] = new_usage
                            modified_count += 1
                            print(f"数据集 {dataset_name}: usage '{original_usage}' -> '{new_usage}'")
                    else:
                        # 长度大于1：至少保证其中有一个存在，否则报错
                        has_any = any(tone in usage_list for tone in tone_values)
                        if not has_any:
                            raise ValueError(f"错误：数据集 '{dataset_name}' 的usage字段中必须至少包含以下tone值之一: {tone_values}, 当前usage: {usage_list}")
    
    # 写入临时yaml文件
    with open(temp_yaml_path, 'w') as f:
        yaml.dump(yaml_data, f, default_flow_style=False, allow_unicode=True, sort_keys=False)
    
    if modified_count > 0:
        print(f'生成临时yaml文件: {temp_yaml_path}, 共修改了 {modified_count} 个数据集的usage字段')
    else:
        print(f'生成临时yaml文件: {temp_yaml_path}')

    return temp_yaml_path


def register_resource(resource_id, resource_paths_config, mode="mb_data_v2", filter_config: Union[str, TrainUnitFilterConfig, None] = None):
    """
    Register a resource with filter configuration.
    
    Args:
        resource_id (str): Unique identifier for the resource
        resource_paths_config (str): Configuration for resource paths
        mode (str): Mode of registration, defaults to "mb_data_v2"
        filter_config (Union[str, TrainUnitFilterConfig, None]): Filter configuration.
            If str: path to JSON config file
            If TrainUnitFilterConfig: direct config object
            If None: use DEFAULT_FILTER_CONFIG
    """
    if mode == "mb_data_v2":
        registry_key = f"{resource_id}-mb_data_v2"
    elif mode == "mb_data_v3":
        registry_key = f"{resource_id}-mb_data_v3"
    else:
        raise ValueError("Invalid mode specified")
    
    @mb_data_config_registry_v2(registry_key)
    def resource_path():
        # 调用预处理函数生成临时yaml文件
        temp_yaml_path = preprocess_yaml(resource_paths_config)
        # 返回配置，使用临时yaml路径
        config = {"registered": temp_yaml_path, "other": []}
        return config
    
    @mb_data_filter_config_registry_v2(registry_key)
    def resource_processor():
        if filter_config is None:
            from multimodal_common.dataset.audio.mb_audio_dataset_v2.mb_audio_processor import DEFAULT_TRAIN_UNIT_FILTER_CONFIG
            return DEFAULT_TRAIN_UNIT_FILTER_CONFIG
        elif isinstance(filter_config, str):
            return load_filter_config_from_json(filter_config)
        else:
            return filter_config

    registered_resources.append(registry_key)

def print_registered_datasets():
    """按需打印所有已注册的数据集名称。"""
    print(f"Registered datasets: {registered_resources}")

import os
import re

def natural_key(s):
    return [int(text) if text.isdigit() else text.lower() for text in re.split(r'(\d+)', s)]

def auto_register_resources_from_folder(folder_path, resource_id_prefix="ASR_PT", filter_config=None):
    """
    批量注册指定文件夹中的所有 YAML 文件，使用自然排序方式。

    在 distribution / ship 仓库里，这些 YAML 数据集配置文件夹（如
    `modelbest_audio_dataset/datasets/configs/train_file/emilia`）已经被
    删除，这里若发现目录不存在则**优雅地跳过**，不阻断 import。
    """
    if not os.path.isabs(folder_path):
        base_dir = os.path.dirname(os.path.abspath(__file__))
        folder_path = os.path.join(base_dir,'../../../../', folder_path)
    if not os.path.isdir(folder_path):
        logger.info(f"⚠️ 跳过注册（目录不存在，distribution 已删除）：{folder_path}")
        return
    yaml_files = [f for f in os.listdir(folder_path) if f.endswith(".yaml") and "json" not in f]
    yaml_files = sorted(yaml_files, key=natural_key)

    for i, yaml_file in enumerate(yaml_files, start=1):
        full_path = os.path.join(folder_path, yaml_file)
        basename = os.path.splitext(os.path.basename(full_path))[0]
        resource_id = f"{resource_id_prefix}.{basename}"
        
        register_resource(
            resource_id=resource_id,
            resource_paths_config=full_path,
            mode="mb_data_v2",
            filter_config=filter_config
        )

    logger.info(f"✅ 成功注册 {resource_id_prefix} 下的 {len(yaml_files)} 个数据集。")

# /user/cuijunbo/train/train_file/ablation/yaml/output_yamls/asr_v3
auto_register_resources_from_folder(
    folder_path="/user/cuijunbo/train/train_file/ablation/yaml_file/group_yaml/asr_v3",
    resource_id_prefix="ASR_PT_Ablation",
    filter_config=ASR_PT_FILTER_CONFIG
)

auto_register_resources_from_folder(
    folder_path="modelbest-audio-dataset/modelbest_audio_dataset/datasets/configs/train_file/emilia",
    resource_id_prefix="Emilia_Standard",
)

auto_register_resources_from_folder(
    folder_path="modelbest-audio-dataset/modelbest_audio_dataset/datasets/configs/train_file/emilia",
    resource_id_prefix="Emilia_Basic"
)

auto_register_resources_from_folder(
    folder_path="modelbest-audio-dataset/modelbest_audio_dataset/datasets/configs/train_file/duplex_conv",
    resource_id_prefix="Duplex_Conv"
)

auto_register_resources_from_folder(
    folder_path="modelbest-audio-dataset/modelbest_audio_dataset/datasets/configs/train_file/pretrain",
    resource_id_prefix="Pretrain"
)

auto_register_resources_from_folder(
    folder_path="modelbest-audio-dataset/modelbest_audio_dataset/datasets/configs/thunlp/group_by_dataset_group_iterator_and_name/mm_sstable/mm_sstable_iterator",
    resource_id_prefix="SFT_Understand"
)

auto_register_resources_from_folder(
    folder_path="modelbest-audio-dataset/modelbest_audio_dataset/datasets/configs/thunlp/group_by_dataset_group_iterator_and_name/mm_sstable/mm_sstable_iterator_textAlign",
    resource_id_prefix="SFT_Generate"
)

auto_register_resources_from_folder(
    folder_path="modelbest-audio-dataset/modelbest_audio_dataset/datasets/configs/thunlp/group_by_dataset_group_iterator_and_name/mm_sstable/mm_sstable_iterator_demucs",
    resource_id_prefix="Omni_Pretrain_Demucs"
)



if __name__ == '__main__':
    import json
    print_registered_datasets()
    data_name_dict = {}
    for data_id in registered_resources:
        data_name_dict[data_id] = None
    
        
    with open('./data_register_dict_v2.json', 'w') as f:
        json.dump(data_name_dict, f, indent=4)
