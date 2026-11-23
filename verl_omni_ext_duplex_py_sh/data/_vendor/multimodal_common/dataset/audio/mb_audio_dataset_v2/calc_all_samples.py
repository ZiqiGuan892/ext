#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
音频数据集样本数量统计工具

核心流程：
1. 读取YAML配置文件，获取数据集100%静态长度
2. 创建小规模采样版本（目标100个样本）进行统计
3. 根据采样结果和原始range配置，推算完整数据集的有效样本数
4. 输出dataset_lengths_*.json和registered_generate_*.json两种格式

"""
from __future__ import annotations

import os
import sys
import yaml
import json
import glob
from typing import Dict, List
from collections import defaultdict
from transformers import AutoTokenizer
from multimodal_common.dataset.audio.mb_audio_dataset_v2.mb_audio_processor import DEFAULT_TRAIN_UNIT_FILTER_CONFIG
from multimodal_common.dataset.audio.mb_audio_dataset_v2.mb_audio_dataset_v2 import SingleSource_MBAudioDataset_v2
from multimodal_common.utils.logger import init_logger
from multimodal_common.dataset.audio.mb_audio_dataset_v2.mb_audio_data_register_v2 import load_filter_config_from_json

logger = init_logger()

def load_config(config_path: str) -> Dict:
    """
    加载YAML配置文件

    Args:
        config_path: YAML配置文件路径

    Returns:
        Dict: 配置文件内容
    """
    with open(config_path, 'r', encoding='utf-8') as f:
        return yaml.safe_load(f)

def save_results(results: Dict, output_path: str):
    """
    保存统计结果到JSON文件

    Args:
        results: 统计结果字典
        output_path: 输出文件路径
    """
    with open(output_path, 'w', encoding='utf-8') as f:
        json.dump(results, f, ensure_ascii=False, indent=4)

def convert_to_task_format(results: Dict) -> Dict:
    """
    将结果转换为按任务类型分组的格式，所有数据集都归类到speech_generate任务下

    Args:
        results: 原始统计结果字典

    Returns:
        Dict: 按任务类型分组的结果字典
    """
    task_results = {
        "speech_generate": {
            "weight": 1.0,
            "datasets": {}
        }
    }
    
    # 遍历每种iterator类型下的所有数据集
    for iterator_type, datasets in results.items():
        for dataset_key in datasets:
            # 将所有数据集添加到speech_generate任务下
            task_results["speech_generate"]["datasets"][dataset_key] = {
                "range": "0 1.0 1.0",
                "weight": None
            }
    
    return task_results

def get_group_name(iterator_name: str) -> str:
    if 'passage_level' in iterator_name:
        return 'passage_level'
    elif 'single_sk' in iterator_name:
        return 'single_sk'
    elif 'omnisft' in iterator_name:
        return 'omnisft'
    elif 'omni_duplex' in iterator_name:
        return 'omni_duplex'
    else:
        return 'mm_sstable'

def parse_range(range_str: str) -> tuple:
    """
    解析range字符串，返回start, end, step

    Args:
        range_str: 格式为"start end step"的字符串

    Returns:
        tuple: (start, end, step)
    """
    parts = range_str.split()
    if len(parts) != 3:
        return 0, 1.0, 1.0
    return float(parts[0]), float(parts[1]), float(parts[2])

def main():
    # 配置文件路径
    filter_config_path = "model_minicpm3o/train_file/4o_pretrain/filter_config_asr0_15.json"
    dataset_filter_config = load_filter_config_from_json(filter_config_path)
    # dataset_filter_config = None
    # config_list = ["/home/wangtianran/test/configs/generate.yaml"]
    config_list = ["/home/wangtianran/test/configs/tts_iter.yaml"]

    for config_path in config_list: 
        # 从配置文件路径提取文件名（不含扩展名）用于输出文件名
        config_basename = os.path.splitext(os.path.basename(config_path))[0]
        
        # 加载配置
        config = load_config(config_path)
        
        # 初始化tokenizer
        tokenizer = AutoTokenizer.from_pretrained('/datasets/zhihu-hdfs/user/tc_agi/xubokai/o2.8/Qwen2_5-7B-Instruct-omni-init-fix-Cosyvoice')
        
        
        # 按iterator类型组织的结果字典
        results = defaultdict(dict)
        
        # 用于存储实际样本计数的字典
        dataset_epoch_status = {}
        
        # 目标采样数量
        TARGET_SAMPLE_SIZE = 100
        
        # 遍历所有数据集
        for dataset_info in config['registered_dataset_info_list']['dataset_info_list']:
            dataset_name = dataset_info['dataset_name']
            iterator_name = dataset_info['iterator_name']
            group_name = get_group_name(iterator_name)
            usage = dataset_info['usage']
            
            logger.info(f"正在统计数据集: {dataset_name}, iterator类型: {iterator_name}")
            
            # 保存原始range
            original_range = dataset_info.get('range', "0 1.0 1.0")
            original_start, original_end, original_step = parse_range(original_range)
            original_data_ratio = original_end - original_start  # 原始数据占比
            
            # 第一步：获取100%数据的静态长度
            # 创建临时yaml文件，设置range为"0 1.0 1.0"
            full_dataset_info = dataset_info.copy()
            full_dataset_info['range'] = "0 1.0 1.0"
            
            temp_config = {
                'registered_dataset_info_list': {
                    'dataset_info_list': [full_dataset_info]
                },
                'other_dataset_info_list': {
                    'dataset_info_list': []
                }
            }
            temp_yaml_path = f'/tmp/temp_{dataset_name}.yaml'
            with open(temp_yaml_path, 'w') as f:
                yaml.dump(temp_config, f)
            
            try:
                # 构建数据集实例获取静态长度
                dataset = SingleSource_MBAudioDataset_v2(
                    ds_name=dataset_name,
                    data_config_str={'registered': temp_yaml_path, 'other': []},
                    llm_tokenizer=tokenizer,
                    max_len=12288,
                    filter_config=dataset_filter_config,
                    num_workers=0,
                    chunk_size=1,
                    prefetch_factor=None,
                    prefetch_chunk_cnt=1,
                )
                
                # 获取100%数据的静态长度
                static_length = len(dataset)
                
                # 构建数据集键名
                dataset_key = f"{iterator_name}:{dataset_name}:{usage}"
                
                logger.info(f"数据集 {dataset_name} 的100%静态样本数量: {static_length}")
                logger.info(f"原始range: {original_range}, 实际使用数据比例: {original_data_ratio:.2%}")
                
                # 第二步：创建采样版本的配置
                # 计算采样比例
                sample_ratio = min(TARGET_SAMPLE_SIZE / static_length, 1.0) if static_length > 0 else 1.0
                
                # 复制并修改数据集配置
                sampled_dataset_info = dataset_info.copy()
                sampled_dataset_info['range'] = f"0 {sample_ratio} 1.0"
                
                # 创建采样配置的临时yaml
                sampled_config = {
                    'registered_dataset_info_list': {
                        'dataset_info_list': [sampled_dataset_info]
                    },
                    'other_dataset_info_list': {
                        'dataset_info_list': []
                    }
                }
                sampled_yaml_path = f'/tmp/temp_sampled_{dataset_name}.yaml'
                with open(sampled_yaml_path, 'w') as f:
                    yaml.dump(sampled_config, f)
                
                # 第三步：统计采样数据集的实际样本数
                sampled_dataset = SingleSource_MBAudioDataset_v2(
                    ds_name=f"sampled_{dataset_name}",
                    data_config_str={'registered': sampled_yaml_path, 'other': []},
                    llm_tokenizer=tokenizer,
                    max_len=12288,
                    filter_config=dataset_filter_config,
                    num_workers=0,
                    chunk_size=1,
                    prefetch_factor=None,
                    prefetch_chunk_cnt=1,
                )
                print(f'len sampled_dataset: {len(sampled_dataset)}')
                # 统计采样数据集的有效样本数
                valid_samples = 0
                for i, (dataset_id, data_list) in enumerate(sampled_dataset):
                    print(dataset_id)
                    split = dataset_id.split('###')
                    dataset_short_name = split[0]
                    epoch = int(split[1])
                    
                    dataset_epoch_status[dataset_short_name] = epoch
                    
                    if dataset_epoch_status[dataset_short_name] < 1:
                        valid_samples += 1
                    
                    # 检查是否所有数据集都至少循环了一轮
                    all_completed = True
                    for k, v in dataset_epoch_status.items():
                        if v < 1:
                            all_completed = False
                            break
                    
                    if all_completed:
                        break
                
                # 计算估计的实际样本数
                estimated_valid_ratio = valid_samples / (static_length * sample_ratio) if static_length * sample_ratio > 0 else 0
                # 考虑原始range的区间大小，计算最终的有效样本数
                estimated_weight_real = int(static_length * estimated_valid_ratio * original_data_ratio)
                
                # 添加结果到字典
                results[group_name][dataset_key] = {
                    "weight_raw": static_length,  # 100%数据量
                    "weight": estimated_weight_real,  # 考虑了原始range和有效比例的实际数据量
                    # "original_range": original_range,
                    # "valid_ratio": estimated_valid_ratio,
                    # "data_ratio": original_data_ratio
                }
                
                logger.info(f"数据集 {dataset_name} 的采样统计结果:")
                logger.info(f"  采样比例: {sample_ratio:.2%}")
                logger.info(f"  采样数量: {int(static_length * sample_ratio)}")
                logger.info(f"  有效样本数: {valid_samples}")
                logger.info(f"  估计有效比例: {estimated_valid_ratio:.2%}")
                logger.info(f"  原始数据比例: {original_data_ratio:.2%}")
                logger.info(f"  估计总有效样本数: {estimated_weight_real}")
                
            except Exception as e:
                logger.error(f"处理数据集 {dataset_name} 时出错: {str(e)}")
            finally:
                # 清理临时文件
                if os.path.exists(temp_yaml_path):
                    os.remove(temp_yaml_path)
                if os.path.exists(sampled_yaml_path):
                    os.remove(sampled_yaml_path)
        
        # 保存结果，文件名包含输入yaml文件信息
        output_path = f"dataset_lengths_{config_basename}.json"
        save_results(dict(results), output_path)
        logger.info(f"统计结果已保存到: {output_path}")
        
        # 保存任务格式结果，文件名包含输入yaml文件信息
        task_results = convert_to_task_format(results)
        task_output_path = f"registered_generate_{config_basename}.json"
        save_results(task_results, task_output_path)
        logger.info(f"任务格式统计结果已保存到: {task_output_path}")
        
        # 打印总结
        logger.info("\n数据集统计结果汇总:")
        for group_name, datasets in results.items():
            total_static = sum(info["weight_raw"] for info in datasets.values())
            total_real = sum(info["weight"] for info in datasets.values())
            logger.info(f"\n{group_name}:")
            logger.info(f"  总静态样本数: {total_static}")
            logger.info(f"  估计总有效样本数: {total_real}")
            logger.info(f"  估计总体有效比例: {(total_real/total_static*100):.2f}% 如果比例过低请检查数据集")
            for dataset_key, info in datasets.items():
                logger.info(f"  - {dataset_key}:")
                logger.info(f"    原始range: {info['original_range']}")
                logger.info(f"    静态样本数(weight_raw): {info['weight_raw']}")
                logger.info(f"    估计有效样本数(weight): {info['weight']}")
                logger.info(f"    估计有效比例: {info['valid_ratio']:.2%}")
                logger.info(f"    原始数据比例: {info['data_ratio']:.2%}")
                logger.info(f"    最终有效比例: {(info['weight']/info['weight_raw']*100):.2f}%")

if __name__ == "__main__":
    main()