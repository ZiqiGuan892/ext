from __future__ import annotations
from modelbest_audio_dataset.core.dataloader.registered_dataset_info import RegisteredDatasetInfoList, RegisteredDatasetInfo
from modelbest_audio_dataset.core.dataloader.other_dataset_info import OtherDatasetInfoList
from pydantic import BaseModel
from typing_extensions import Self
import yaml
import json
from typing import Dict, List, Optional
from modelbest_audio_dataset.core.shared import MBDatasetCenter
from modelbest_audio_dataset.core.dataloader.magic_range import MagicRange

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

dataset_register = ResourceRegistry()
registered_resources = []

def register_resource(resource_id, resource_name, mode="dataset", iterator_class=None, dataset_group=None, usage=None):

    if mode == "dataset":
        registry_key = f"{resource_id}"
    else:
        raise ValueError("Invalid mode specified")
    
    @dataset_register(registry_key)
    def resource_path():
        config = {"registered": resource_name, 
                  "iterator_class": iterator_class, 
                  "dataset_group": dataset_group, 
                  "usage": usage}
        return config

    registered_resources.append(registry_key)

def print_registered_datasets():
    """按需打印所有已注册的数据集名称。"""
    print(f"Registered datasets: {registered_resources}")
    

def batch_register_resources(resource_names: List[str], prefix: str, mode: str = "dataset", 
                           iterator_class: Optional[str] = None, 
                           dataset_group: Optional[str] = None, 
                           usage: Optional[str] = None):
    """
    批量注册资源，自动为每个资源生成带有前缀和递增编号的 resource_id。
    
    Args:
        resource_names: 资源名称列表
        prefix: resource_id 的前缀
        mode: 资源模式，默认为 "dataset"
        iterator_class: 迭代器类名
        dataset_group: 数据集组名
        usage: 资源用途
    """
    for i, resource_name in enumerate(resource_names, start=1):
        resource_id = f"{prefix}_{i}"
        register_resource(
            resource_id=resource_id,
            resource_name=resource_name,
            mode=mode,
            iterator_class=iterator_class,
            dataset_group=dataset_group,
            usage=usage
        )
    print(f"Successfully registered {len(resource_names)} resources with prefix '{prefix}'")


batch_register_resources(
    resource_names=[
                "voice.supplier.lrts_2024-09-21-1001-to-2000",
                "voice.supplier.podcast_index_2024-11-30-1001-to-2000",
                "voice.supplier.qtfm_2024-09-22-1001-to-2000",
                "voice.supplier.xmly_2024-09-23-1001-to-2000",
    ],
    prefix="ASR.Audiobook",
    mode="dataset",
    iterator_class="passage_level_audio_asr_iterator",
    dataset_group="passage_level",
    usage="ASR"
)

batch_register_resources(
    resource_names=[
                "voice.supplier.xyz_2024-12-04--part-1-2",
                "voice.supplier.xyz_2024-12-04--part-2-2",
                "voice.crawl_yunting_2024-11-11-1-to-1000",
                "voice.crawl_yunting_2024-11-11-1001-to-2000",
                "voice.supplier.apple_podcast_2024-09-23-1001-to-2000",
                "voice.supplier.en_podcast_2024-09-21-1-to-1000",
                "voice.supplier.en_podcast_2024-09-21-1001-to-2000",
                "voice.supplier.en_podcast_2024-09-21-2001-to-2776",
    ],
    prefix="ASR.Podcast",
    mode="dataset",
    iterator_class="passage_level_audio_asr_iterator",
    dataset_group="passage_level",
    usage="ASR"
)

batch_register_resources(
    resource_names=[
                "voice.netdisk_part2_2024-09-26-1-to-1000",
                "voice.netdisk_part2_2024-09-26-1001-to-2000",
                "voice.netdisk_part2_2024-09-26-2001-to-3000",
                "voice.netdisk_part2_2024-09-26-3001-to-4000",
                "voice.netdisk_part2_2024-09-26-4001-to-5000",
                "voice.netdisk_part2_2024-09-26-5001-to-5091",
                "voice.netdisk_part3_2024-09-25-1001-to-2000",
                "voice.netdisk_part3_2024-09-25-2001-to-2703",
                "voice.netdisk_part4-1001-to-2000",
    ],
    prefix="ASR.Netdisk",
    mode="dataset",
    iterator_class="passage_level_audio_asr_iterator",
    dataset_group="passage_level",
    usage="ASR"
)

batch_register_resources(
    resource_names=[
                "voice.supplier.bilibili_2024-10-14-1001-to-2000",
                "voice.supplier.bilibili_2024-10-14-2001-to-3000",
    ],
    prefix="ASR.Bilibili",
    mode="dataset",
    iterator_class="passage_level_audio_asr_iterator",
    dataset_group="passage_level",
    usage="ASR"
)

batch_register_resources(
    resource_names=[
    "voice.youtube-njt-video_2025-03-17_0-1709"
    ],
    prefix="ASR.Youtube",
    mode="dataset",
    iterator_class="passage_level_audio_asr_iterator",
    dataset_group="passage_level",
    usage="ASR"
)

