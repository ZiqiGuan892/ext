# Copyright (c) 2026, MiniCPM-O migration (data-audio agent).
"""受控副本（_vendor）路径引导 — RL 适配版。

把 _vendor 目录插入 sys.path 最前，使 modelbest_audio_dataset /
multimodal_common / train_unit_storage / metadata_api_service 以原包名生效。

同时预注册 modelbest_audio_dataset 的所有子包到 sys.modules，
确保 pickle.load 反序列化 TurnAwareDuplexTrainUnit 时能找到 BaseTrainUnit 类。
"""
import os
import sys
import types as _types

_VENDOR_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "_vendor")


def ensure_vendor_on_path():
    """把受控副本目录插入 sys.path（幂等）。"""
    if _VENDOR_DIR not in sys.path:
        sys.path.insert(0, _VENDOR_DIR)
    return _VENDOR_DIR


# 模块 import 时自动执行
ensure_vendor_on_path()

# ---- 预注册 modelbest_audio_dataset 子包 ----
# __init__.py 的 import 链依赖 modelbest_sdk_toolkits（云存储），在纯数据读取场景
# 不需要。预注册子包到 sys.modules 后，pickle.load 能正常找到 BaseTrainUnit。
_vendor_root = os.path.join(_VENDOR_DIR, "modelbest_audio_dataset")


def _ensure_pkg(pkg_name, pkg_dir):
    """确保包在 sys.modules 中存在且带有 __path__。"""
    mod = sys.modules.get(pkg_name)
    if mod is None:
        mod = _types.ModuleType(pkg_name)
        sys.modules[pkg_name] = mod
    if os.path.isdir(pkg_dir):
        mod.__path__ = [pkg_dir]


for _name, _subpath in [
    ("modelbest_audio_dataset", ""),
    ("modelbest_audio_dataset.core", "core"),
    ("modelbest_audio_dataset.core.shared", "core/shared"),
    ("modelbest_audio_dataset.datasets", "datasets"),
    ("modelbest_audio_dataset.datasets.shared", "datasets/shared"),
    ("modelbest_audio_dataset.datasets.shared.train_units", "datasets/shared/train_units"),
]:
    _ensure_pkg(_name, os.path.join(_vendor_root, _subpath))

# ---- 尝试正常导入 BaseTrainUnit ----
# 如果 __init__.py 的导入链因缺少云存储依赖（filechunkio 等）而失败，
# 创建最小化的 BaseTrainUnit（pydantic BaseModel 子类）供 pickle 反序列化使用。
try:
    from modelbest_audio_dataset.core.shared.base_train_unit_iterator import BaseTrainUnit  # noqa: F401
    import modelbest_audio_dataset.core.shared as _shared_mod
    _shared_mod.BaseTrainUnit = BaseTrainUnit
except Exception as e:
    print(f"[vendor_bootstrap] Cannot import BaseTrainUnit normally: {e}", flush=True)
    from pydantic import BaseModel

    shared_mod = sys.modules.get("modelbest_audio_dataset.core.shared")
    if shared_mod is None:
        shared_mod = _types.ModuleType("modelbest_audio_dataset.core.shared")
        sys.modules["modelbest_audio_dataset.core.shared"] = shared_mod
    if not hasattr(shared_mod, "BaseTrainUnit"):
        class BaseTrainUnit(BaseModel):
            pass
        shared_mod.BaseTrainUnit = BaseTrainUnit

# ---- ks3 stub ----
# ks3 是华为内部 S3 SDK，PyPI 上没有，读本地 SSTable 文件不需要它。
try:
    import ks3  # noqa: F401
except ImportError:
    import ks3_stub  # noqa: F401
