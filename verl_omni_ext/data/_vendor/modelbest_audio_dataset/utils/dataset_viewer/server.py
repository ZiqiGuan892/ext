#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
文件名: server.py
作者: Weiyue Sun
邮箱: sunweiyue@modelbest.cn
创建日期: 2025-10-23
描述: DatasetViewer - FastAPI Server 实现

提供 RESTful API 和静态文件服务。

Copyright (c) 2025 Weiyue Sun
"""

from __future__ import annotations
from modelbest_audio_dataset.utils.html_visualize.common_audio_annotation import (
    CommonAudioAnnotation,
)

import json
import logging
import traceback
import webbrowser
from collections.abc import MutableMapping
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional
from dataclasses import dataclass, field

from fastapi import FastAPI, HTTPException, Response
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from starlette.types import Receive, Scope, Send

from .protocol import DatasetViewerProtocol


@dataclass
class ViewerConfig:
    """Dataset Viewer 显示配置

    用于配置 Viewer 中显示哪些 Feature，以及 Feature 组合快捷方式。

    Args:
        visible_features: 要显示的 Feature 名称列表（为 None 时显示全部）
        feature_combinations: Feature 组合快捷方式，格式 {组合名: [feature1, feature2, ...]}

    Example:
        >>> config = ViewerConfig(
        ...     visible_features=["stereo_audio_ob", "train_unit_turn_based_viz"],
        ...     feature_combinations={
        ...         "训练数据预览": ["stereo_audio_ob", "train_unit_turn_based_viz"],
        ...         "VAD 对比": ["user_audio_ob", "user_vad_viz", "assistant_vad_viz"],
        ...     }
        ... )
        >>> dataset.serve(port=8000, viewer_config=config)
    """
    visible_features: Optional[List[str]] = None
    feature_combinations: Dict[str, List[str]] = field(default_factory=dict)

# 配置日志
logger = logging.getLogger(__name__)
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s [%(levelname)s] %(message)s',
    datefmt='%H:%M:%S'
)


class NoCacheStaticFiles(StaticFiles):
    """禁用缓存的静态文件服务（用于开发调试）"""

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        # 拦截响应并添加 no-cache 头
        async def send_wrapper(message: MutableMapping[str, Any]) -> None:
            if message["type"] == "http.response.start":
                headers = list(message.get("headers", []))
                # 移除可能存在的缓存相关头
                headers = [(k, v) for k, v in headers if k.lower()
                           not in (b"cache-control", b"etag", b"expires")]
                # 添加 no-cache 头
                headers.append(
                    (b"cache-control", b"no-cache, no-store, must-revalidate"))
                headers.append((b"pragma", b"no-cache"))
                headers.append((b"expires", b"0"))
                message["headers"] = headers
            await send(message)

        # type: ignore[arg-type]
        await super().__call__(scope, receive, send_wrapper)


class DatasetViewer:
    """数据集可视化服务

    接受多个实现 DatasetViewerProtocol 的数据集，提供 Web UI。

    Args:
        datasets: 数据集字典，key 为数据集名称，value 为数据集对象

    Example:
        >>> # 单数据集模式
        >>> datasets = {"我的数据集": MyDataset()}
        >>> viewer = DatasetViewer(datasets)
        >>> viewer.serve(port=8000, open_browser=True)

        >>> # 多数据集模式
        >>> datasets = {
        ...     "训练集": train_dataset,
        ...     "测试集": test_dataset,
        ...     "验证集": val_dataset
        ... }
        >>> viewer = DatasetViewer(datasets)
        >>> viewer.serve(port=8000)
    """

    def __init__(
        self,
        datasets: Dict[str, DatasetViewerProtocol],
        viewer_config: Optional[ViewerConfig] = None
    ):
        """初始化 DatasetViewer

        Args:
            datasets: 数据集字典，key 为数据集名称，value 为数据集对象
            viewer_config: 显示配置（可选），用于配置显示哪些 Feature 和组合快捷方式

        Raises:
            TypeError: 如果 datasets 不是 Dict 类型
            ValueError: 如果 datasets 为空

        Note:
            - 强制要求 Dict 格式，不支持单数据集的自动包装
            - 即使只有一个数据集，也必须提供名称
            - UI 会根据数据集数量自动显示/隐藏数据集选择器
        """
        # 类型验证
        if not isinstance(datasets, dict):
            raise TypeError(
                "datasets must be a Dict[str, DatasetViewerProtocol]. "
                f"Got {type(datasets).__name__} instead.\n"
                "Example: viewer = DatasetViewer({'我的数据集': dataset})"
            )

        # 空字典验证
        if not datasets:
            raise ValueError(
                "datasets cannot be empty. "
                "Please provide at least one dataset.\n"
                "Example: viewer = DatasetViewer({'数据集': dataset})"
            )

        self.datasets = datasets
        self.viewer_config = viewer_config or ViewerConfig()
        self.app = FastAPI(title="Dataset Viewer", version="2.0.0")

        # 添加 CORS 中间件（解决跨域问题）
        self.app.add_middleware(
            CORSMiddleware,
            allow_origins=["*"],
            allow_credentials=True,
            allow_methods=["*"],
            allow_headers=["*"],
            expose_headers=["Content-Length", "Content-Range"],
        )

        # 默认数据集名称（按字典序第一个）
        self.default_dataset_name = sorted(datasets.keys())[0]

        # 🚀 预计算：启动时缓存所有样本列表和 Feature 类型
        # 避免每次请求时重复扫描文件系统
        logger.info("🔍 开始预计算数据集信息...")
        self._sample_cache: Dict[str, list[str]] = {}
        self._feature_cache: Dict[str, dict] = {}

        for name, dataset in self.datasets.items():
            try:
                # 预先扫描样本列表
                samples = dataset.list_samples()
                self._sample_cache[name] = samples

                # 预先获取 Feature 类型（应用 visible_features 过滤）
                all_features = dataset.get_feature_types()
                if self.viewer_config.visible_features is not None:
                    # 仅保留 visible_features 中的 Feature
                    features = {
                        k: v for k, v in all_features.items()
                        if k in self.viewer_config.visible_features
                    }
                else:
                    features = all_features
                self._feature_cache[name] = features

                logger.info(
                    f"  ✓ {name}: {len(samples)} 个样本, {len(features)} 个 Features")
            except Exception as e:
                logger.error(f"❌ 预计算失败：dataset={name}", exc_info=True)
                raise

        logger.info(f"✅ 预计算完成！已缓存 {len(self.datasets)} 个数据集的元数据")

        # 注册路由
        self._register_routes()

        # 挂载静态文件目录
        static_dir = Path(__file__).parent / "static"
        if static_dir.exists():
            self.app.mount(
                "/static", NoCacheStaticFiles(directory=str(static_dir)), name="static")

    def _get_dataset(self, dataset_name: str | None = None) -> DatasetViewerProtocol:
        """获取指定数据集

        Args:
            dataset_name: 数据集名称，如果为 None 则返回默认数据集

        Returns:
            数据集对象

        Raises:
            HTTPException: 如果数据集不存在
        """
        name = dataset_name or self.default_dataset_name

        if name not in self.datasets:
            available = list(self.datasets.keys())
            logger.warning(f"⚠️ Dataset '{name}' 不存在，可用: {available}")
            raise HTTPException(
                status_code=404,
                detail=f"Dataset '{name}' not found. Available: {available}"
            )

        return self.datasets[name]

    def _register_routes(self) -> None:
        """注册 API 路由"""

        @self.app.get("/")
        async def index() -> FileResponse:
            """主页面"""
            static_dir = Path(__file__).parent / "static"
            index_path = static_dir / "index.html"
            if not index_path.exists():
                raise HTTPException(
                    status_code=404, detail="index.html not found")
            return FileResponse(index_path)

        @self.app.get("/api/view-config")
        async def get_view_config() -> JSONResponse:
            """获取 Viewer 显示配置

            Returns:
                {
                    "visible_features": ["feature1", ...] | null,
                    "feature_combinations": {
                        "组合名": ["feature1", "feature2", ...],
                        ...
                    }
                }
            """
            try:
                logger.info("📡 API Request: GET /api/view-config")
                config = {
                    "visible_features": self.viewer_config.visible_features,
                    "feature_combinations": self.viewer_config.feature_combinations
                }
                logger.info(
                    f"✅ API Response: 200 OK (combinations: {len(self.viewer_config.feature_combinations)})")
                return JSONResponse(config)
            except Exception as e:
                logger.error(f"❌ API Error: GET /api/view-config - {type(e).__name__}: {str(e)}")
                raise HTTPException(status_code=500, detail=str(e))

        @self.app.get("/api/datasets")
        async def list_datasets() -> JSONResponse:
            """获取所有数据集的元数据

            Returns:
                [
                    {
                        "name": "训练集",
                        "sample_count": 1000,
                        "feature_types": ["audio", "vad", "asr"]
                    },
                    ...
                ]
            """
            try:
                logger.info(f"📡 API Request: GET /api/datasets")
                start_time = datetime.now()

                datasets_info = []
                for name in self.datasets.keys():
                    # 🚀 直接从缓存读取，避免重复扫描
                    samples = self._sample_cache[name]
                    sample_count = len(samples)

                    # 🚀 直接从缓存读取 Feature 类型
                    features = self._feature_cache[name]
                    feature_types = list(features.keys())

                    datasets_info.append({
                        "name": name,
                        "sample_count": sample_count,
                        "feature_types": feature_types
                    })
                    logger.debug(
                        f"  ✓ Dataset '{name}': {sample_count} samples, {len(feature_types)} features")

                elapsed = (datetime.now() - start_time).total_seconds() * 1000
                logger.info(
                    f"✅ API Response: 200 OK ({len(datasets_info)} datasets, {elapsed:.1f}ms)")
                return JSONResponse(datasets_info)
            except Exception as e:
                logger.error(
                    f"❌ API Error: GET /api/datasets - {type(e).__name__}: {str(e)}")
                logger.error(f"   Traceback:\n{traceback.format_exc()}")
                raise HTTPException(status_code=500, detail=str(e))

        @self.app.get("/api/samples")
        async def list_samples(
            page: int = 1,
            limit: int = 100,
            dataset: str | None = None,
            search: str | None = None
        ) -> JSONResponse:
            """获取样本列表（分页 + 搜索）

            Args:
                page: 页码（从 1 开始）
                limit: 每页数量
                dataset: 数据集名称（可选，默认第一个数据集）
                search: 搜索关键词（可选，过滤样本 ID）

            Returns:
                {
                    "samples": ["sample_001", ...],
                    "total": 1000,
                    "page": 1,
                    "limit": 100
                }
            """
            try:
                logger.info(
                    f"📡 API Request: GET /api/samples (dataset={dataset}, page={page}, limit={limit}, search={search})")
                start_time = datetime.now()

                # 获取数据集名称
                dataset_name = dataset if dataset else self.default_dataset_name
                if dataset_name not in self.datasets:
                    logger.warning(f"⚠️  Dataset not found: '{dataset_name}'")
                    raise HTTPException(
                        status_code=404,
                        detail=f"Dataset '{dataset_name}' not found"
                    )

                # 🚀 直接从缓存读取样本列表
                all_samples = self._sample_cache[dataset_name]
                
                # 🔍 搜索过滤（在所有样本中搜索）
                if search:
                    search_lower = search.lower()
                    all_samples = [s for s in all_samples if search_lower in s.lower()]
                
                total = len(all_samples)

                # 分页
                start = (page - 1) * limit
                end = start + limit
                samples = all_samples[start:end]

                elapsed = (datetime.now() - start_time).total_seconds() * 1000
                logger.info(
                    f"✅ API Response: 200 OK ({len(samples)} samples, page {page}/{(total + limit - 1) // limit}, {elapsed:.1f}ms)")
                return JSONResponse({
                    "samples": samples,
                    "total": total,
                    "page": page,
                    "limit": limit
                })
            except HTTPException:
                raise
            except Exception as e:
                logger.error(
                    f"❌ API Error: GET /api/samples - {type(e).__name__}: {str(e)}")
                logger.error(f"   Traceback:\n{traceback.format_exc()}")
                raise HTTPException(status_code=500, detail=str(e))

        @self.app.get("/api/features")
        async def get_feature_types(dataset: str | None = None) -> JSONResponse:
            """获取所有 Feature 的类型信息

            Args:
                dataset: 数据集名称（可选，默认第一个数据集）

            Returns:
                {
                    "feature_name": {
                        "category": "media" | "anno",
                        "suffix": "mp3" | "json",
                        "editable": "true" | "false"
                    },
                    ...
                }
            """
            try:
                # 获取数据集名称
                dataset_name = dataset if dataset else self.default_dataset_name
                if dataset_name not in self.datasets:
                    logger.warning(f"⚠️ Dataset '{dataset_name}' 不存在")
                    raise HTTPException(
                        status_code=404,
                        detail=f"Dataset '{dataset_name}' not found"
                    )

                # 🚀 直接从缓存读取 Feature 类型
                features = self._feature_cache[dataset_name]
                logger.info(
                    f"📡 GET /api/features?dataset={dataset_name} → {len(features)} Features ✓")
                return JSONResponse(features)
            except HTTPException:
                raise
            except Exception as e:
                logger.error(
                    f"❌ GET /api/features?dataset={dataset_name}", exc_info=True)
                raise HTTPException(status_code=500, detail=str(e))

        @self.app.get("/api/samples/{sample_id}/features")
        async def get_sample_features(
            sample_id: str,
            dataset: str | None = None
        ) -> JSONResponse:
            """获取指定样本的所有 Feature 元数据

            Args:
                sample_id: 样本 ID
                dataset: 数据集名称（可选，默认第一个数据集）

            Returns:
                {
                    "feature_name": {
                        "url": "/api/media/audio/sample_001",
                        "size": 5242880,  # bytes
                        "exists": true
                    },
                    ...
                }
            """
            try:
                ds = self._get_dataset(dataset)
                features = ds.get_feature_types()
                result: Dict[str, Dict[str, Any]] = {}
                missing_features = []

                for feature_name, feature_info in features.items():
                    try:
                        feature_path = ds.get_feature_path(
                            sample_id, feature_name)
                        category = str(feature_info["category"])

                        if feature_path.exists():
                            # 构建 URL
                            if category == "media":
                                url = f"/api/media/{feature_name}/{sample_id}"
                            else:  # anno
                                url = f"/api/annotation/{feature_name}/{sample_id}"

                            result[feature_name] = {
                                "url": url,
                                "size": feature_path.stat().st_size,
                                "exists": True
                            }
                        else:
                            result[feature_name] = {
                                "url": None,
                                "size": 0,
                                "exists": False
                            }
                            missing_features.append(feature_name)
                    except FileNotFoundError:
                        result[feature_name] = {
                            "url": None,
                            "size": 0,
                            "exists": False
                        }
                        missing_features.append(feature_name)

                # 记录缺失的 Feature（WARNING 级别）
                if missing_features:
                    logger.warning(
                        f"⚠️ 样本 {sample_id} 缺失 {len(missing_features)} 个 Features: {missing_features[:3]}...")

                logger.info(
                    f"📡 GET /api/samples/{sample_id}/features → {len(result)} Features ({len(result) - len(missing_features)} 存在) ✓")
                return JSONResponse(result)
            except Exception as e:
                logger.error(
                    f"❌ GET /api/samples/{sample_id}/features", exc_info=True)
                raise HTTPException(status_code=500, detail=str(e))

        @self.app.get("/api/media/{feature_name}/{sample_id}")
        async def get_media(
            feature_name: str,
            sample_id: str,
            dataset: str | None = None
        ) -> FileResponse:
            """获取媒体文件（音频、视频、图像等）

            Args:
                feature_name: Feature 名称
                sample_id: 样本 ID
                dataset: 数据集名称（可选，默认第一个数据集）

            Returns:
                文件内容（支持 Range Request 的流式传输）
            """
            try:
                ds = self._get_dataset(dataset)
                feature_path = ds.get_feature_path(
                    sample_id, feature_name)

                if not feature_path.exists():
                    logger.warning(f"⚠️ Media 文件不存在: {feature_path}")
                    raise HTTPException(
                        status_code=404, detail=f"File not found: {feature_path}")

                # 检查是否是 media 类型
                features = ds.get_feature_types()
                if feature_name not in features:
                    logger.warning(f"⚠️ Feature 不存在: {feature_name}")
                    raise HTTPException(
                        status_code=404, detail=f"Feature not found: {feature_name}")

                feature_category = str(features[feature_name]["category"])
                if feature_category != "media":
                    logger.warning(
                        f"⚠️ Feature {feature_name} 不是 media 类型: {feature_category}")
                    raise HTTPException(
                        status_code=400, detail=f"Feature {feature_name} is not a media type")

                # 返回文件（FastAPI 自动处理 Range Request）
                file_size = feature_path.stat().st_size
                logger.info(
                    f"📡 GET /api/media/{feature_name}/{sample_id} → {file_size} bytes ✓")
                return FileResponse(
                    feature_path,
                    media_type=self._guess_media_type(feature_path.suffix)
                )
            except HTTPException:
                raise
            except Exception as e:
                logger.error(
                    f"❌ GET /api/media/{feature_name}/{sample_id}", exc_info=True)
                raise HTTPException(status_code=500, detail=str(e))

        @self.app.get("/api/annotation/{feature_name}/{sample_id}")
        async def get_annotation(
            feature_name: str,
            sample_id: str,
            dataset: str | None = None
        ) -> JSONResponse:
            """获取标注 JSON

            Args:
                feature_name: Feature 名称
                sample_id: 样本 ID
                dataset: 数据集名称（可选，默认第一个数据集）

            Returns:
                标注数据（JSON）
            """
            try:
                ds = self._get_dataset(dataset)
                feature_path = ds.get_feature_path(
                    sample_id, feature_name)

                if not feature_path.exists():
                    logger.warning(f"⚠️ Annotation 文件不存在: {feature_path}")
                    raise HTTPException(
                        status_code=404, detail=f"File not found: {feature_path}")

                # 检查是否是 anno 类型
                features = ds.get_feature_types()
                if feature_name not in features:
                    logger.warning(f"⚠️ Feature 不存在: {feature_name}")
                    raise HTTPException(
                        status_code=404, detail=f"Feature not found: {feature_name}")

                feature_category = str(features[feature_name]["category"])
                if feature_category != "anno":
                    logger.warning(
                        f"⚠️ Feature {feature_name} 不是 annotation 类型: {feature_category}")
                    raise HTTPException(
                        status_code=400, detail=f"Feature {feature_name} is not an annotation type")

                # 读取 JSON
                with open(feature_path, "r", encoding="utf-8") as f:
                    data = json.load(f)

                logger.info(
                    f"📡 GET /api/annotation/{feature_name}/{sample_id} → {len(str(data))} bytes ✓")
                return JSONResponse(data)
            except HTTPException:
                raise
            except json.JSONDecodeError as e:
                logger.error(f"❌ JSON 解析错误: {feature_path}", exc_info=True)
                raise HTTPException(
                    status_code=500, detail=f"Invalid JSON: {e}")
            except Exception as e:
                logger.error(
                    f"❌ GET /api/annotation/{feature_name}/{sample_id}", exc_info=True)
                raise HTTPException(status_code=500, detail=str(e))

        @self.app.post("/api/annotation/{feature_name}/{sample_id}")
        async def save_annotation(
            feature_name: str,
            sample_id: str,
            content: Dict,
            dataset: str | None = None
        ) -> JSONResponse:
            """保存标注 JSON

            Args:
                feature_name: Feature 名称
                sample_id: 样本 ID
                content: 标注内容（JSON）
                dataset: 数据集名称（可选，默认第一个数据集）

            Returns:
                {"success": true, "message": "Saved"}
            """
            try:
                logger.info(
                    f"💾 POST /api/annotation/{feature_name}/{sample_id} - 开始保存...")
                ds = self._get_dataset(dataset)

                # 检查是否可编辑
                features = ds.get_feature_types()
                if feature_name not in features:
                    logger.warning(f"⚠️ Feature 不存在: {feature_name}")
                    raise HTTPException(
                        status_code=404, detail=f"Feature not found: {feature_name}")

                feature_info = features[feature_name]
                editable_value = feature_info.get("editable", False)
                # 支持多种格式：bool True, 字符串 "true", 整数 1
                is_editable = str(editable_value).lower() in ("true", "1")
                if not is_editable:
                    logger.warning(f"⚠️ Feature {feature_name} 不可编辑")
                    raise HTTPException(
                        status_code=403, detail=f"Feature {feature_name} is not editable")

                # 前端数据预处理（添加缺失字段和转换类型）
                if "anno_name" not in content:
                    # 使用 feature_name 作为默认值
                    content["anno_name"] = feature_name
                    logger.debug(f"  添加缺失字段: anno_name={feature_name}")

                # 移除前端额外字段（CommonAudioAnnotation 不接受）
                if "audio_duration" in content:
                    content.pop("audio_duration")
                    logger.debug("  移除前端额外字段: audio_duration")

                # 转换 bg_color：字符串 → Color 对象
                if "intervals" in content:
                    from modelbest_audio_dataset.utils.html_visualize.common_audio_annotation import Color
                    import re
                    converted_count = 0
                    for interval in content["intervals"]:
                        if "bg_color" in interval and isinstance(interval["bg_color"], str):
                            color_str = interval["bg_color"]

                            # 处理 rgb(...) 格式
                            if color_str.startswith("rgb"):
                                match = re.match(
                                    r"rgba?\((\d+),\s*(\d+),\s*(\d+)", color_str)
                                if match:
                                    r, g, b = match.groups()
                                    interval["bg_color"] = Color(
                                        r=int(r), g=int(g), b=int(b)
                                    )
                                    converted_count += 1
                            # 处理 #RRGGBB 格式
                            elif color_str.startswith("#"):
                                hex_color = color_str.lstrip("#")
                                interval["bg_color"] = Color(
                                    r=int(hex_color[0:2], 16),
                                    g=int(hex_color[2:4], 16),
                                    b=int(hex_color[4:6], 16)
                                )
                                converted_count += 1

                    if converted_count > 0:
                        logger.debug(
                            f"  转换颜色格式: {converted_count} 个 intervals")

                # 将 Dict 转换为 CommonAudioAnnotation 模型（自动验证）
                try:
                    annotation = CommonAudioAnnotation(**content)
                    interval_count = len(
                        annotation.intervals) if annotation.intervals else 0
                    logger.debug(f"  数据验证通过: {interval_count} 个 intervals")
                except Exception as e:
                    logger.error(
                        f"❌ 数据验证失败: {str(e)}\n  数据样例: {str(content)[:200]}...", exc_info=True)
                    raise

                # 调用数据集的保存方法
                try:
                    feature_path = ds.get_feature_path(sample_id, feature_name)
                    ds.save_annotation(sample_id, feature_name, annotation)
                    file_size = feature_path.stat().st_size if feature_path.exists() else 0
                    logger.info(
                        f"✅ 保存成功: {feature_path} ({file_size} bytes, {interval_count} intervals)")
                except Exception as e:
                    logger.error(
                        f"❌ 保存失败: sample={sample_id}, feature={feature_name}", exc_info=True)
                    raise

                return JSONResponse({"success": True, "message": "Saved"})
            except HTTPException:
                raise
            except Exception as e:
                logger.error(
                    f"❌ POST /api/annotation/{feature_name}/{sample_id} - 未知错误", exc_info=True)
                raise HTTPException(status_code=500, detail=str(e))

        @self.app.get("/api/random")
        async def random_sample(dataset: str | None = None) -> JSONResponse:
            """随机抽样

            Args:
                dataset: 数据集名称（可选，默认第一个数据集）

            Returns:
                {"sample_id": "sample_001"}
            """
            try:
                ds = self._get_dataset(dataset)
                sample_id = ds.random_sample()
                logger.info(
                    f"📡 GET /api/random?dataset={dataset} → {sample_id} ✓")
                return JSONResponse({"sample_id": sample_id})
            except HTTPException:
                raise
            except Exception as e:
                logger.error(
                    f"❌ GET /api/random?dataset={dataset}", exc_info=True)
                raise HTTPException(status_code=500, detail=str(e))

    def _guess_media_type(self, suffix: str) -> str:
        """根据文件后缀推断 MIME 类型

        Args:
            suffix: 文件后缀（如 ".mp3"）

        Returns:
            MIME 类型字符串
        """
        suffix = suffix.lower()
        mime_types = {
            ".mp3": "audio/mpeg",
            ".wav": "audio/wav",
            ".ogg": "audio/ogg",
            ".mp4": "video/mp4",
            ".webm": "video/webm",
            ".jpg": "image/jpeg",
            ".jpeg": "image/jpeg",
            ".png": "image/png",
            ".gif": "image/gif",
        }
        return mime_types.get(suffix, "application/octet-stream")

    def serve(
        self,
        port: int = 8000,
        host: str = "127.0.0.1",
        open_browser: bool = True,
        dataset_name: str | None = None
    ) -> None:
        """启动服务器

        Args:
            port: 端口号
            host: 主机地址（单机默认 127.0.0.1）
            open_browser: 是否自动打开浏览器
            dataset_name: 数据集名称（用于日志显示，可选）
        """
        import uvicorn

        url = f"http://{host}:{port}"

        # 启动日志
        logger.info("=" * 70)
        logger.info("🚀 Dataset Viewer 服务启动")
        logger.info("=" * 70)
        logger.info(f"📊 数据集: {len(self.datasets)} 个")
        for name in self.datasets.keys():
            sample_count = len(self._sample_cache[name])
            feature_count = len(self._feature_cache[name])
            logger.info(
                f"   - {name}: {sample_count} 样本, {feature_count} Features")
        logger.info(f"🌐 服务地址: {url}")
        logger.info(f"📖 API 文档: {url}/docs")
        if open_browser:
            logger.info(f"🖥️  浏览器: 自动打开")
        logger.info("=" * 70)

        # 打开浏览器
        if open_browser:
            logger.info(f"🌐 打开浏览器: {url}")
            webbrowser.open(url)

        try:
            # 启动服务器
            # 注意：URL 编码（如 %E6%BC%94%E7%A4%BA）是 HTTP 标准行为
            # 这不是 bug，所有 Web 服务器都会这样显示
            uvicorn.run(self.app, host=host, port=port, log_level="info")
        except KeyboardInterrupt:
            logger.info("\n🛑 服务已停止（用户中断）")
        except Exception as e:
            logger.error(f"❌ 服务异常停止: {e}", exc_info=True)
            raise
