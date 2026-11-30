#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
文件名: metaclass.py
作者: Weiyue Sun
邮箱: sunweiyue@modelbest.cn
创建日期: 2025-10-13
创建时间: 23:32:57
描述: 元类和命名空间实现

包含：
- Assignment: 记录单次赋值操作
- BlueprintNamespace: 自定义命名空间，拦截类体执行
- DatasetBlueprintMeta: 数据集蓝图元类
- DatasetBlueprint: 数据集蓝图基类

核心机制：
1. __prepare__ 返回自定义命名空间
2. 命名空间拦截赋值操作，收集 Feature 和 ProcessorCall
3. __new__ 创建最终类并附加收集到的数据

Copyright (c) 2025 Weiyue Sun
"""

from __future__ import annotations
from typing import Any, List, Dict, Tuple, MutableMapping, TYPE_CHECKING, Optional
from pathlib import Path
from dataclasses import dataclass

if TYPE_CHECKING:
    from modelbest_audio_dataset.utils.dataset_viewer import ViewerConfig

from modelbest_audio_dataset.core.production.blueprint_driven_production.recording.feature import Feature
from modelbest_audio_dataset.core.production.blueprint_driven_production.recording.processor_call import ProcessorCall
from modelbest_audio_dataset.core.production.blueprint_driven_production.recording.dataset_definition import DatasetDefinition

# Validation 层
from modelbest_audio_dataset.core.production.blueprint_driven_production.validation.definition_validator import (
    DefinitionValidator,
    ValidationError,
)
from modelbest_audio_dataset.core.production.blueprint_driven_production.validation.config_merger import ConfigMerger

# Graph 层
from modelbest_audio_dataset.core.production.blueprint_driven_production.graph import (
    GraphBuilder,
    GraphValidator,
)

# Execution 层
from modelbest_audio_dataset.core.production.blueprint_driven_production.execution import DatasetExecutor

if TYPE_CHECKING:
    from modelbest_audio_dataset.core.production.blueprint_driven_production.graph.computation_graph import ComputationGraph
    from modelbest_audio_dataset.utils.html_visualize.common_audio_annotation import CommonAudioAnnotation


@dataclass
class Assignment:
    """
    记录单次赋值操作

    用于记录用户在DatasetBlueprint类体中的每一次赋值，
    供后续验证和配置合并使用。
    """
    variable_name: str  # 变量名
    value: object       # 赋值的对象
    order: int          # 赋值顺序（从0开始递增）


class BlueprintNamespace(MutableMapping[str, Any]):
    """
    蓝图命名空间（记录员）

    职责（诚实记录，不做语义判断）：
    1. 记录所有赋值操作
    2. 给 Feature 绑定变量名
    3. 收集 Feature
    4. 收集 ProcessorCall
    """

    def __init__(self) -> None:
        super().__init__()
        self._data: Dict[str, Any] = {}

        # 原有收集
        self._features: List[Feature[Any]] = []
        self._processor_calls: List[ProcessorCall] = []
        self._call_counter = 0

        # 新增：记录所有赋值操作
        self._assignments: List[Assignment] = []
        self._assignment_counter = 0

        # 用于跟踪已收集的ProcessorCall（避免重复收集）
        self._seen_calls: set[int] = set()

    def __setitem__(self, key: str, value: object) -> None:
        # 1. 记录赋值（无条件，诚实记录）
        self._assignments.append(Assignment(
            variable_name=key,
            value=value,
            order=self._assignment_counter
        ))
        self._assignment_counter += 1

        # 2. 收集Feature和ProcessorCall（简化逻辑，不做验证）
        if isinstance(value, Feature):
            # 绑定变量名（如果未绑定）
            if value.variable_name is None:
                value.variable_name = key

            # 收集 Feature
            self._features.append(value)

            # 如果携带ProcessorCall，收集之
            if hasattr(value, '_pending_call') and value._pending_call is not None:
                call = value._pending_call

                # 只在第一次遇到时记录（通过对象ID判断，更健壮）
                call_obj_id = id(call)
                if call_obj_id not in self._seen_calls:
                    call.call_id = self._call_counter
                    self._call_counter += 1
                    self._processor_calls.append(call)
                    self._seen_calls.add(call_obj_id)

                # 清除临时属性
                value._pending_call = None

        # 3. 存储到命名空间
        self._data[key] = value

    def __getitem__(self, key: str) -> Any:
        return self._data[key]

    def __delitem__(self, key: str) -> None:
        del self._data[key]

    def __iter__(self) -> Any:
        return iter(self._data)

    def __len__(self) -> int:
        return len(self._data)


class DatasetBlueprintMeta(type):
    """数据集蓝图元类"""

    @classmethod
    def __prepare__(
        metacls,
        name: str,
        bases: Tuple[type, ...], /,
        **kwds: object
    ) -> MutableMapping[str, object]:
        """
        在类体执行之前被调用，返回用于存储类属性的命名空间

        这是关键：我们在这里激活蓝图上下文！
        """
        if name == 'DatasetBlueprint':
            return {}
        return BlueprintNamespace()

    def __new__(
        mcs,
        name: str,
        bases: Tuple[type, ...],
        namespace: dict[str, object],
        **kwargs: object
    ) -> type:
        """创建最终的类"""
        if name == 'DatasetBlueprint':
            return super().__new__(mcs, name, bases, namespace)

        if not isinstance(namespace, BlueprintNamespace):
            raise RuntimeError("namespace 必须是 BlueprintNamespace")

        # 1. 从 Feature._producer 反向收集 ProcessorCall（方案 B）
        processor_calls_from_producer: List[ProcessorCall] = []
        seen_producer_calls: set[int] = set()

        for feature in namespace._features:
            if feature._producer is not None:
                proc_call = feature._producer
                # 去重（多个输出 Feature 可能指向同一个 ProcessorCall）
                if id(proc_call) not in seen_producer_calls:
                    processor_calls_from_producer.append(proc_call)
                    seen_producer_calls.add(id(proc_call))

        # 2. 合并 ProcessorCall（反向收集 + 双赋值模式）
        all_processor_calls = processor_calls_from_producer + namespace._processor_calls

        # 3. 去重（避免同一个 ProcessorCall 被收集两次）
        final_processor_calls: List[ProcessorCall] = []
        seen_all_calls: set[int] = set()

        for proc_call in all_processor_calls:
            if id(proc_call) not in seen_all_calls:
                final_processor_calls.append(proc_call)
                seen_all_calls.add(id(proc_call))

        # 收集原始数据（包含赋值记录）
        dataset_definition = DatasetDefinition(
            features=namespace._features.copy(),
            processor_calls=final_processor_calls,
            assignments=namespace._assignments.copy()
        )

        namespace['_dataset_definition'] = dataset_definition
        return super().__new__(mcs, name, bases, dict(namespace))


class DatasetBlueprint(metaclass=DatasetBlueprintMeta):
    """
    数据集蓝图基类

    职责：只持有原始数据

    使用方式：
        class MyDataset(DatasetBlueprint):
            # 源特征
            raw_text = Feature(str, name="原始文本")

            # 处理器
            upper_op = UppercaseProcessor_BP()
            upper_text = upper_op(raw_text)
    """

    _dataset_definition: DatasetDefinition = DatasetDefinition([], [])

    def __init__(
        self,
        dataset_folder: str | None = None,
        dataset_name: str | None = None,
        # 向后兼容（deprecated）
        base_dir: str | None = None,
    ) -> None:
        """
        初始化数据集实例

        参数：
            dataset_folder: 数据集文件夹完整路径（推荐，新 API）
            dataset_name: 数据集显示名称（可选，默认从 folder 名提取）
            base_dir: [废弃] 数据根目录，与旧版 dataset_name 配合使用

        新 API 示例：
            dataset = MyDataset(dataset_folder="/path/to/data/my_dataset")
            dataset = MyDataset(
                dataset_folder="/path/to/data/my_dataset",
                dataset_name="我的数据集"  # 自定义显示名称
            )

        旧 API（废弃，但仍支持）：
            dataset = MyDataset(dataset_name="my_dataset", base_dir="/path/to/data")

        执行步骤：
        1. 保存基本信息
        2. 验证定义并合并配置
        3. 构建并验证计算图
        4. 创建执行器

        如果定义有误，会在初始化时立即抛出 ValidationError
        """
        import warnings
        from pathlib import Path

        self._definition = self.__class__._dataset_definition

        # 处理新旧 API 兼容性
        if dataset_folder is not None:
            # 新 API：dataset_folder
            folder = Path(dataset_folder)
            self._dataset_folder = folder
            self._dataset_name = dataset_name if dataset_name is not None else folder.name
            # 为了内部兼容性，base_dir 设置为 folder 的父目录
            self._base_dir = str(folder.parent)
            self._actual_dataset_name = folder.name  # 用于路径构建
        elif base_dir is not None and dataset_name is not None:
            # 旧 API：base_dir + dataset_name（deprecated）
            warnings.warn(
                "使用 base_dir + dataset_name 已废弃，请改用 dataset_folder 参数。\n"
                f"  旧 API: MyDataset(dataset_name='{dataset_name}', base_dir='{base_dir}')\n"
                f"  新 API: MyDataset(dataset_folder='{base_dir}/{dataset_name}')",
                DeprecationWarning,
                stacklevel=2
            )
            self._dataset_folder = Path(base_dir) / dataset_name
            self._dataset_name = dataset_name
            self._base_dir = base_dir
            self._actual_dataset_name = dataset_name
        else:
            raise ValueError(
                "必须提供 dataset_folder 参数，或者同时提供 base_dir 和 dataset_name。\n"
                "推荐使用新 API：MyDataset(dataset_folder='/path/to/data/my_dataset')"
            )

        # 1. 验证定义并合并配置
        self._prepare_definition()

        # 2. 构建并验证图
        self._graph = self._build_and_validate_graph()

        # 3. 创建执行器
        self._executor = DatasetExecutor(
            self._graph, self._actual_dataset_name, self._base_dir)

    def _prepare_definition(self) -> None:
        """验证定义并合并配置"""
        validator = DefinitionValidator(self._definition)
        validator.validate()

        merger = ConfigMerger(self._definition)
        merger.merge_configs()

    def _build_and_validate_graph(self) -> 'ComputationGraph':
        """构建并验证计算图"""
        builder = GraphBuilder(self._definition)
        graph = builder.build()

        validator = GraphValidator(graph)
        result = validator.validate()

        if not result.is_valid:
            error_msg = "\n".join(f"  • {error}" for error in result.errors)
            raise ValidationError(f"计算图验证失败:\n{error_msg}")

        return graph

    def get_definition(self) -> DatasetDefinition:
        """
        获取数据集定义

        注意：定义已在 __init__ 中验证和配置合并
        """
        return self._definition

    def show_definition(self) -> None:
        """展示数据集定义"""
        self._definition.show_definition()

    @classmethod
    def get_metadata(cls) -> Any:  # 返回 DatasetMetadata，但避免循环导入
        """
        获取数据集元数据

        返回:
            DatasetMetadata 对象

        注意：需要导入 metadata 模块才能使用此方法
        """
        from modelbest_audio_dataset.core.production.blueprint_driven_production.metadata import build_metadata

        return build_metadata(cls._dataset_definition, cls.__name__)

    def run(
        self,
        max_retries: int = 1,
        cpu_workers: int | None = None,
        gpu_workers: int | None = None
    ) -> None:
        """
        运行数据集生产流程

        参数:
            max_retries: 单个样本的最大重试次数（默认 1）
            cpu_workers: CPU 任务的并行进程数（默认 1）
            gpu_workers: GPU 任务的并行进程数（默认根据 gpu_per_worker 和可用 GPU 数量自动计算）
        """
        self._executor.run(
            max_retries=max_retries,
            cpu_workers=cpu_workers,
            gpu_workers=gpu_workers
        )

    def dry_run(self) -> None:
        """
        Dry run模式：分析当前状态，打印待处理信息但不执行
        """
        self._executor.dry_run()

    # ==================== Dataset Viewer Protocol 实现 ====================

    def list_samples(self) -> List[str]:
        """
        返回数据集中所有样本的 ID 列表（DatasetViewerProtocol）

        实现策略：
        1. 优先从源 Feature（无生产者）扫描
        2. 如果源 Feature 无数据（如断裂软链接），fallback 到其他 Feature
        """
        from modelbest_audio_dataset.core.production.blueprint_driven_production.storage import FilePathManager

        manager = FilePathManager(self._base_dir)

        # 优先尝试源 Feature
        source_features = [
            f for f in self._definition.features if f._producer is None]
        
        for feature in source_features:
            feature_name = feature.variable_name or "unknown"
            sample_ids = manager.scan_file_ids(
                dataset_name=self._actual_dataset_name,
                feature_name=feature_name,
                tag=feature.tag,
                suffix=feature.suffix
            )
            if sample_ids:
                return sorted(sample_ids)

        # Fallback：尝试所有 Feature（处理断裂软链接场景）
        for feature in self._definition.features:
            feature_name = feature.variable_name or "unknown"
            sample_ids = manager.scan_file_ids(
                dataset_name=self._actual_dataset_name,
                feature_name=feature_name,
                tag=feature.tag,
                suffix=feature.suffix
            )
            if sample_ids:
                return sorted(sample_ids)

        return []

    def get_feature_types(self) -> Dict[str, Dict[str, Any]]:
        """
        返回数据集的 Feature 类型信息（DatasetViewerProtocol）

        返回格式：
        {
            "feature_name": {
                "category": "media" | "anno",
                "suffix": "mp3" | "json" | ...,
                "editable": True | False
            }
        }

        类型判断规则：
        - bytes → "media"
        - CommonAudioAnnotation 子类 → "anno"
        - 其他 BaseModel → 忽略（不返回）
        """
        import inspect
        from modelbest_audio_dataset.utils.html_visualize.common_audio_annotation import (
            CommonAudioAnnotation,
        )

        result = {}

        for feature in self._definition.features:
            feature_name = feature.variable_name
            if not feature_name:
                continue

            # 判断类型
            category = None
            if feature.dtype == bytes:
                category = "media"
            elif (
                inspect.isclass(feature.dtype)
                and issubclass(feature.dtype, CommonAudioAnnotation)
            ):
                category = "anno"
            else:
                # 其他 BaseModel 类型忽略
                continue

            result[feature_name] = {
                "category": category,
                "suffix": feature.suffix,
                "editable": feature.editable,
            }

        return result

    def get_feature_path(self, sample_id: str, feature_name: str) -> Path:
        """
        返回指定样本的指定 Feature 的文件路径（DatasetViewerProtocol）

        Args:
            sample_id: 样本 ID
            feature_name: Feature 名称

        Returns:
            文件的绝对路径

        Raises:
            ValueError: 如果 feature_name 不存在
            FileNotFoundError: 如果文件不存在
        """
        from modelbest_audio_dataset.core.production.blueprint_driven_production.storage import FilePathManager

        # 查找 Feature
        feature = None
        for f in self._definition.features:
            if f.variable_name == feature_name:
                feature = f
                break

        if feature is None:
            raise ValueError(f"Feature '{feature_name}' 不存在")

        # 生成路径
        tag = feature.tag
        manager = FilePathManager(self._base_dir)
        file_path = manager.get_feature_path(
            dataset_name=self._actual_dataset_name,
            feature_name=feature_name,
            file_id=sample_id,
            tag=tag,
            suffix=feature.suffix
        )

        # 检查文件是否存在
        if not file_path.exists():
            raise FileNotFoundError(f"文件不存在: {file_path}")

        return file_path

    def random_sample(self) -> Optional[str]:
        """
        随机返回一个样本 ID（DatasetViewerProtocol）

        Returns:
            随机样本 ID，如果数据集为空则返回 None
        """
        import random

        samples = self.list_samples()
        if not samples:
            return None
        return random.choice(samples)

    def save_annotation(
        self, sample_id: str, feature_name: str, data: "CommonAudioAnnotation"
    ) -> None:
        """
        保存编辑后的标注数据（DatasetViewerProtocol）

        Args:
            sample_id: 样本 ID
            feature_name: Feature 名称
            data: CommonAudioAnnotation 数据模型

        Raises:
            ValueError: 如果 Feature 不存在或不可编辑
        """
        from modelbest_audio_dataset.utils.html_visualize.common_audio_annotation import (
            CommonAudioAnnotation,
        )

        # 查找 Feature
        feature = None
        for f in self._definition.features:
            if f.variable_name == feature_name:
                feature = f
                break

        if feature is None:
            raise ValueError(f"Feature '{feature_name}' 不存在")

        # 检查是否可编辑
        if not feature.editable:
            raise ValueError(f"Feature '{feature_name}' 不可编辑")

        # 获取文件路径
        file_path = self.get_feature_path(sample_id, feature_name)

        # 保存 JSON
        file_path.parent.mkdir(parents=True, exist_ok=True)
        json_content = data.model_dump_json(indent=2)
        with open(file_path, "w", encoding="utf-8") as file_handle:
            file_handle.write(json_content)

    def serve(
        self,
        port: int = 8000,
        host: str = "127.0.0.1",
        open_browser: bool = True,
        dataset_name: Optional[str] = None,
        viewer_config: Optional["ViewerConfig"] = None
    ) -> None:
        """
        启动 Dataset Viewer Web 服务（DatasetViewerProtocol + 便捷方法）

        Args:
            port: 服务端口，默认 8000
            host: 服务地址，默认 127.0.0.1
            open_browser: 是否自动打开浏览器，默认 True
            dataset_name: 数据集显示名称，默认使用 self._dataset_name
            viewer_config: Viewer 显示配置（可选），用于配置显示哪些 Feature 和组合快捷方式
        """
        from modelbest_audio_dataset.utils.dataset_viewer import DatasetViewer, ViewerConfig
        from modelbest_audio_dataset.utils.dataset_viewer.protocol import DatasetViewerProtocol
        from typing import cast

        # 使用显示名称或默认名称
        display_name = dataset_name or self._dataset_name

        # 包装为 Dict（DatasetViewer 要求）
        # 类型转换：DatasetBlueprint 实现了 DatasetViewerProtocol
        datasets: Dict[str, DatasetViewerProtocol] = {
            display_name: cast(DatasetViewerProtocol, self)}

        # 启动 Viewer
        viewer = DatasetViewer(datasets, viewer_config=viewer_config)
        viewer.serve(port=port, host=host, open_browser=open_browser)

    @staticmethod
    def serve_multiple(
        datasets: "Dict[str, DatasetBlueprint] | List[DatasetBlueprint]",
        port: int = 8000,
        host: str = "127.0.0.1",
        open_browser: bool = True,
        viewer_config: Optional["ViewerConfig"] = None
    ) -> None:
        """
        启动 Dataset Viewer Web 服务，同时展示多个数据集

        Args:
            datasets: 数据集字典或列表
                - Dict[str, DatasetBlueprint]: key 为显示名称，value 为数据集实例
                - List[DatasetBlueprint]: 自动使用各数据集的 dataset_name 作为显示名称
            port: 服务端口，默认 8000
            host: 服务地址，默认 127.0.0.1
            open_browser: 是否自动打开浏览器，默认 True
            viewer_config: Viewer 显示配置（可选），用于配置显示哪些 Feature 和组合快捷方式

        Example:
            # 方式 1：使用 Dict（推荐，可自定义显示名称）
            DatasetBlueprint.serve_multiple({
                "训练集": train_dataset,
                "测试集": test_dataset,
            }, port=8000)

            # 方式 2：使用 List（自动使用 dataset_name）
            DatasetBlueprint.serve_multiple([train_dataset, test_dataset], port=8000)

            # 方式 3：带 Feature 组合配置
            from modelbest_audio_dataset.utils.dataset_viewer import ViewerConfig
            config = ViewerConfig(
                visible_features=["stereo_audio_ob", "train_unit_turn_based_viz"],
                feature_combinations={
                    "训练数据预览": ["stereo_audio_ob", "train_unit_turn_based_viz"],
                }
            )
            DatasetBlueprint.serve_multiple(datasets, viewer_config=config)

        Raises:
            ValueError: 如果 datasets 为空
            TypeError: 如果 datasets 类型不正确
        """
        from modelbest_audio_dataset.utils.dataset_viewer import DatasetViewer, ViewerConfig
        from modelbest_audio_dataset.utils.dataset_viewer.protocol import DatasetViewerProtocol
        from typing import cast

        # 参数验证
        if not datasets:
            raise ValueError("datasets 不能为空，请至少提供一个数据集")

        # 标准化为 Dict[str, DatasetViewerProtocol]
        datasets_dict: Dict[str, DatasetViewerProtocol]

        if isinstance(datasets, list):
            # List 模式：使用 dataset_name 作为 key
            datasets_dict = {}
            for ds in datasets:
                if not isinstance(ds, DatasetBlueprint):
                    raise TypeError(
                        f"List 中的元素必须是 DatasetBlueprint 实例，"
                        f"got {type(ds).__name__}"
                    )
                name = ds._dataset_name
                if name in datasets_dict:
                    raise ValueError(
                        f"数据集名称 '{name}' 重复，请使用 Dict 模式并指定不同的显示名称"
                    )
                datasets_dict[name] = cast(DatasetViewerProtocol, ds)
        elif isinstance(datasets, dict):
            # Dict 模式：直接使用提供的名称
            datasets_dict = {}
            for name, ds in datasets.items():
                if not isinstance(ds, DatasetBlueprint):
                    raise TypeError(
                        f"Dict 中的值必须是 DatasetBlueprint 实例，"
                        f"key='{name}' got {type(ds).__name__}"
                    )
                datasets_dict[name] = cast(DatasetViewerProtocol, ds)
        else:
            raise TypeError(
                f"datasets 必须是 Dict[str, DatasetBlueprint] 或 List[DatasetBlueprint]，"
                f"got {type(datasets).__name__}"
            )

        # 启动 Viewer
        viewer = DatasetViewer(datasets_dict, viewer_config=viewer_config)
        viewer.serve(port=port, host=host, open_browser=open_browser)
