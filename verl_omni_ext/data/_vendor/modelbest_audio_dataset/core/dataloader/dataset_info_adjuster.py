"""
数据集信息调整器 - 支持小数据集权重自动调整

功能：
1. 在线调整：对 RangedDatasetInfoList 进行 in-place 权重调整
2. 离线调整：读取 yaml 文件，调整后输出到新文件

使用场景：
- 当 allow_empty_partition=True 且存在 row < world_size 的小数据集时
- 小数据集只在部分 rank 可见，导致实际采样比例偏离配置的权重
- 通过调整权重，使实际全局采样比例接近用户期望

使用示例：
    # 在线调整（construct_dataloader 内部使用）
    adjuster = DatasetInfoAdjuster(world_size=256)
    result = adjuster.adjust_weights(dataset_info_list, method="approximate")
    
    # 离线调整（用户脚本使用）
    result = DatasetInfoAdjuster.adjust_yaml_file(
        input_yaml="config/dataset_info.yaml",
        output_yaml="config/dataset_info_adjusted.yaml",
        world_size=256,
        method="exact"
    )

Copyright (c) 2025
"""
from __future__ import annotations

import logging
from typing import List, Literal, Optional, Tuple

import yaml

from modelbest_audio_dataset.modelbest_sdk_toolkits.ranged_dataloader import (
    RangedDatasetInfo,
    RangedDatasetInfoList,
)
from modelbest_audio_dataset.core.dataloader.weight_adjuster import (
    AdjustmentResult,
    adjust_weights_for_small_datasets,
)
from modelbest_audio_dataset.core.dataloader.dataset_info_yaml import DatasetInfoYaml

logger = logging.getLogger(__name__)


class DatasetInfoAdjustmentResult:
    """数据集信息调整结果
    
    Attributes:
        adjusted_count: 调整的小数据集数量
        small_dataset_names: 小数据集名称列表
        small_dataset_rows: 小数据集行数列表
        original_weights: 原始权重列表
        adjusted_weights: 调整后权重列表
        world_size: 分布式训练的 world_size
        detail: 详细的调整结果（来自 weight_adjuster）
    """
    
    def __init__(
        self,
        adjusted_count: int,
        small_dataset_names: List[str],
        small_dataset_rows: List[int],
        original_weights: List[float],
        adjusted_weights: List[float],
        world_size: int = 0,
        detail: Optional[AdjustmentResult] = None,
    ):
        self.adjusted_count = adjusted_count
        self.small_dataset_names = small_dataset_names
        self.small_dataset_rows = small_dataset_rows
        self.original_weights = original_weights
        self.adjusted_weights = adjusted_weights
        self.world_size = world_size
        self.detail = detail
    
    def __repr__(self) -> str:
        return (
            f"DatasetInfoAdjustmentResult("
            f"adjusted_count={self.adjusted_count}, "
            f"small_datasets={self.small_dataset_names})"
        )
    
    def summary(self) -> str:
        """生成人类可读的调整摘要"""
        if self.adjusted_count == 0:
            return "无需调整：所有数据集的行数 >= world_size"
        
        lines = [
            f"调整了 {self.adjusted_count} 个小数据集的权重（world_size={self.world_size}）：",
            "",
        ]
        for i, name in enumerate(self.small_dataset_names):
            rows = self.small_dataset_rows[i]
            orig_w = self.original_weights[i]
            new_w = self.adjusted_weights[i]
            # 计算权重变化倍数
            if orig_w > 0:
                multiplier = new_w / orig_w
                mult_str = f"(×{multiplier:.2f})"
            else:
                mult_str = ""
            lines.append(
                f"  [{i+1}] {name}"
            )
            lines.append(
                f"      行数: {rows} (< world_size {self.world_size}，缺 {self.world_size - rows} 行)"
            )
            lines.append(
                f"      配置权重: {orig_w:.6f} → 调整后权重: {new_w:.6f} {mult_str}"
            )
            # 显示实际比例变化（如果有 detail）
            if self.detail and i < len(self.detail.original_actual_ratios):
                orig_ratio = self.detail.original_actual_ratios[i]
                exp_ratio = self.detail.expected_ratios[i]
                act_ratio = self.detail.actual_ratios[i]
                lines.append(
                    f"      期望比例: {exp_ratio:.4f}"
                )
                lines.append(
                    f"      实际比例: {orig_ratio:.4f}（调整前） → {act_ratio:.4f}（调整后）"
                )
            lines.append("")
        
        if self.detail:
            lines.append(f"调整误差: {self.detail.error:.6f}")
            lines.append(f"调整方法: {self.detail.method}")
        
        return "\n".join(lines)


class DatasetInfoAdjuster:
    """数据集信息调整器
    
    用于解决小数据集在分布式场景下的权重配比偏差问题。
    
    Args:
        world_size: 分布式训练的 world_size
    """
    
    def __init__(self, world_size: int):
        if world_size <= 0:
            raise ValueError(f"world_size must be positive, got {world_size}")
        self.world_size = world_size
    
    def adjust_weights(
        self,
        dataset_info_list: RangedDatasetInfoList,
        method: Literal["approximate", "exact"] = "approximate",
    ) -> DatasetInfoAdjustmentResult:
        """对 RangedDatasetInfoList 进行 in-place 权重调整
        
        Args:
            dataset_info_list: 数据集信息列表（将被 in-place 修改）
            method: 调整方法
                - "approximate": 近似解（快速，适用于小占比数据集）
                - "exact": 精确解（数值求解，适用于任意情况）
        
        Returns:
            DatasetInfoAdjustmentResult: 调整结果
        
        Note:
            - 只调整 row < world_size 的数据集
            - 调整后会重新归一化权重
        """
        infos = dataset_info_list.dataset_info_list
        
        if not infos:
            return DatasetInfoAdjustmentResult(
                adjusted_count=0,
                small_dataset_names=[],
                small_dataset_rows=[],
                original_weights=[],
                adjusted_weights=[],
                world_size=self.world_size,
            )
        
        # 提取权重和行数
        weights = []
        rows = []
        for info in infos:
            weights.append(info.weight if info.weight is not None else 1.0)
            # 从 row_range 获取行数
            if info.row_range is not None:
                rows.append(info.row_range.total_num_rows)
            else:
                # 无 row_range 时，假设行数足够大，不需要调整
                rows.append(self.world_size)
        
        # 识别小数据集
        small_indices = [i for i, r in enumerate(rows) if r < self.world_size]
        
        if not small_indices:
            return DatasetInfoAdjustmentResult(
                adjusted_count=0,
                small_dataset_names=[],
                small_dataset_rows=[],
                original_weights=[],
                adjusted_weights=[],
                world_size=self.world_size,
            )
        
        # 调用 weight_adjuster 进行调整
        adjusted_weights, detail = adjust_weights_for_small_datasets(
            dataset_weights=weights,
            dataset_rows=rows,
            world_size=self.world_size,
            method=method,
        )
        
        # 收集小数据集信息
        small_names = [infos[i].name for i in small_indices]
        small_rows = [rows[i] for i in small_indices]
        original_small_weights = [weights[i] for i in small_indices]
        adjusted_small_weights = [adjusted_weights[i] for i in small_indices]
        
        # In-place 更新权重
        for i, new_weight in enumerate(adjusted_weights):
            infos[i].weight = new_weight
        
        return DatasetInfoAdjustmentResult(
            adjusted_count=len(small_indices),
            small_dataset_names=small_names,
            small_dataset_rows=small_rows,
            original_weights=original_small_weights,
            adjusted_weights=adjusted_small_weights,
            world_size=self.world_size,
            detail=detail,
        )
    
    @classmethod
    def adjust_yaml_file(
        cls,
        input_yaml: str,
        output_yaml: str,
        world_size: int,
        method: Literal["approximate", "exact"] = "exact",
    ) -> DatasetInfoAdjustmentResult:
        """离线调整 yaml 文件中的权重
        
        读取 DatasetInfoYaml 格式的 yaml 文件，调整权重后输出到新文件。
        
        Args:
            input_yaml: 输入 yaml 文件路径
            output_yaml: 输出 yaml 文件路径
            world_size: 分布式训练的 world_size
            method: 调整方法（默认 "exact"，离线场景推荐使用精确解）
        
        Returns:
            DatasetInfoAdjustmentResult: 调整结果
        
        Example:
            result = DatasetInfoAdjuster.adjust_yaml_file(
                input_yaml="config/dataset_info.yaml",
                output_yaml="config/dataset_info_adjusted.yaml",
                world_size=256,
            )
            print(result.summary())
        """
        # 加载 yaml
        dataset_info_yaml = DatasetInfoYaml.load_dataset_info_yaml(input_yaml)
        
        # 转换为 RangedDatasetInfoList
        from modelbest_audio_dataset.core.dataloader.constructor import merge_dataset_info_list
        
        dataset_info_list = merge_dataset_info_list(
            dataset_info_yaml.registered_dataset_info_list,
            dataset_info_yaml.other_dataset_info_list,
            weight_apply_multiply_row_count=False,  # 不在这里应用，保持原始权重
        )
        
        # 调整权重
        adjuster = cls(world_size=world_size)
        result = adjuster.adjust_weights(dataset_info_list, method=method)
        
        # 写回权重到原始结构
        # 注意：这里需要更新原始 yaml 结构中的权重
        _update_yaml_weights(dataset_info_yaml, dataset_info_list)
        
        # 保存到输出文件
        _save_yaml(dataset_info_yaml, output_yaml)
        
        logger.info(f"权重调整完成，已保存到 {output_yaml}")
        
        return result


def _update_yaml_weights(
    yaml_obj: DatasetInfoYaml,
    adjusted_list: RangedDatasetInfoList,
) -> None:
    """将调整后的权重更新回 yaml 对象
    
    通过 name 匹配来更新权重。
    """
    # 构建 name -> weight 的映射
    name_to_weight = {
        info.name: info.weight
        for info in adjusted_list.dataset_info_list
    }
    
    # 更新 registered_dataset_info_list
    if yaml_obj.registered_dataset_info_list:
        for info in yaml_obj.registered_dataset_info_list.dataset_info_list:
            # RangedDatasetInfo.name 使用的是 ckpt_name
            name = info.ckpt_name
            if name in name_to_weight:
                # 转换为 Python float 以避免 yaml 序列化问题
                info.weight = float(name_to_weight[name])
    
    # 更新 other_dataset_info_list
    if yaml_obj.other_dataset_info_list:
        for info in yaml_obj.other_dataset_info_list.dataset_info_list:
            # OtherDatasetInfo 使用 ckpt_name（由 dataset_path 自动生成）
            name = info.ckpt_name if info.ckpt_name else info.dataset_path
            if name in name_to_weight:
                # 转换为 Python float 以避免 yaml 序列化问题
                info.weight = float(name_to_weight[name])


def _save_yaml(yaml_obj: DatasetInfoYaml, output_path: str) -> None:
    """保存 DatasetInfoYaml 到文件"""
    data = {
        "registered_dataset_info_list": yaml_obj.registered_dataset_info_list.model_dump()
        if yaml_obj.registered_dataset_info_list else None,
        "other_dataset_info_list": yaml_obj.other_dataset_info_list.model_dump()
        if yaml_obj.other_dataset_info_list else None,
    }
    
    with open(output_path, 'w', encoding='utf-8') as f:
        yaml.dump(data, f, sort_keys=False, allow_unicode=True)


def main():
    """CLI 入口：离线调整小数据集权重
    
    使用示例：
        PYTHONPATH=. .venv/base/bin/python -m modelbest_audio_dataset.core.dataloader.dataset_info_adjuster \\
            --storage-yaml config/storage_setting.yaml \\
            --input config/dataset_info.yaml \\
            --output config/dataset_info_adjusted.yaml \\
            --world-size 256 \\
            --method exact
    """
    import argparse
    
    parser = argparse.ArgumentParser(
        description="离线调整小数据集权重，使实际全局采样比例接近配置值",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
示例：
    # 使用精确方法调整（推荐）
    python -m modelbest_audio_dataset.core.dataloader.dataset_info_adjuster \\
        --storage-yaml config/storage_setting.yaml \\
        --input config/dataset_info.yaml \\
        --output config/dataset_info_adjusted.yaml \\
        --world-size 256

    # 使用近似方法调整（更快，适用于小占比数据集）
    python -m modelbest_audio_dataset.core.dataloader.dataset_info_adjuster \\
        --storage-yaml config/storage_setting.yaml \\
        --input config/dataset_info.yaml \\
        --output config/dataset_info_adjusted.yaml \\
        --world-size 256 \\
        --method approximate

说明：
    当数据集行数 < world_size 时，只有部分 rank 能看到该数据集，
    导致实际全局采样比例偏离用户配置的权重比例。
    本工具通过调整这些小数据集的权重来补偿这种偏差。

    --storage-yaml 必须提供的原因：
    权重调整需要知道每个数据集的实际行数，而行数是从 SSTable 的
    metadata 中读取的。storage_setting.yaml 定义了数据集的存储位置，
    必须先加载它才能访问 SSTable 获取行数。
        """,
    )
    
    parser.add_argument(
        "--storage-yaml", "-s",
        type=str,
        required=True,
        help="storage_setting.yaml 路径（必须提供，用于加载数据集元信息以获取行数）",
    )
    parser.add_argument(
        "--input", "-i",
        type=str,
        required=True,
        help="输入的 dataset_info.yaml 文件路径",
    )
    parser.add_argument(
        "--output", "-o",
        type=str,
        required=True,
        help="输出的调整后 yaml 文件路径",
    )
    parser.add_argument(
        "--world-size", "-w",
        type=int,
        required=True,
        help="分布式训练的 world_size",
    )
    parser.add_argument(
        "--method", "-m",
        type=str,
        choices=["exact", "approximate"],
        default="exact",
        help="调整方法：exact（精确，数值求解）或 approximate（近似，线性公式）。默认 exact",
    )
    
    args = parser.parse_args()
    
    # 检查文件存在性
    import os
    if not os.path.exists(args.storage_yaml):
        raise FileNotFoundError(f"storage_setting.yaml 不存在: {args.storage_yaml}")
    if not os.path.exists(args.input):
        raise FileNotFoundError(f"输入文件不存在: {args.input}")
    
    # 加载 storage_setting
    from modelbest_audio_dataset.core.shared import MBDatasetCenter
    print(f"加载 storage_setting: {args.storage_yaml}")
    MBDatasetCenter.load_storage_setting(args.storage_yaml)
    
    # 执行调整
    print(f"输入文件: {args.input}")
    print(f"输出文件: {args.output}")
    print(f"world_size: {args.world_size}")
    print(f"调整方法: {args.method}")
    print()
    
    result = DatasetInfoAdjuster.adjust_yaml_file(
        input_yaml=args.input,
        output_yaml=args.output,
        world_size=args.world_size,
        method=args.method,
    )
    
    print()
    print("=" * 60)
    print(result.summary())
    print("=" * 60)
    
    if result.adjusted_count > 0:
        # 检查是否可行
        if result.detail and not result.detail.is_feasible:
            print("\n❌ 警告：某些数据集的期望占比超过理论上限 (row/world_size)")
            print("   调整后的实际比例无法达到期望比例")
            print("   解决方案:")
            print("   1. 降低这些小数据集的权重配比")
            print("   2. 增加数据量")
            print("   3. 减小 world_size")
            print(f"\n   已输出调整后的文件（使用最接近的可达比例）: {args.output}")
        else:
            print(f"\n✅ 已调整 {result.adjusted_count} 个小数据集的权重")
            print(f"   输出文件: {args.output}")
    else:
        print("\n✅ 无需调整：所有数据集的行数 >= world_size")


if __name__ == "__main__":
    main()

