'Warm-start caches for formal exported_train_unit startup.'

from __future__ import annotations

import hashlib
import logging
import os
import pickle
import threading
import time
from pathlib import Path
from typing import Any, Dict, Iterable, Optional, Set, Tuple

logger = logging.getLogger(__name__)

_DATASET_INFO_PATCH_APPLIED = False
_ORIGINAL_LOAD_DATASET_INFO_YAML = None


def _env_on(name: str, default: bool = True) -> bool:
    if os.environ.get("OMNI_DATALOADER") != "1":
        return False
    raw = os.environ.get(name, "1" if default else "0").strip().lower()
    if raw in {"1", "true", "yes", "on"}:
        return True
    if raw in {"0", "false", "no", "off"}:
        return False
    return default


def _runtime_cache_root(env_name: str, default_leaf: str) -> Path:
    override = os.environ.get(env_name, "").strip()
    if override:
        path = Path(override)
    else:
        formtrain = (
            os.environ.get("FORMTRAIN")
            or os.environ.get("TRAIN_REPO")
            or os.environ.get("REPO_ROOT")
            or ""
        ).strip()
        if formtrain:
            path = Path(formtrain).resolve().parent / ".runtime" / default_leaf
        else:
            path = Path("/tmp") / default_leaf
    path.mkdir(parents=True, exist_ok=True)
    return path


def partition_cache_fingerprint(column_dirs: Iterable[str]) -> str:
    """Fingerprint column dirs + formal prepare sentinels (not full tree walk)."""
    h = hashlib.sha256()
    for d in sorted({os.path.abspath(x) for x in column_dirs}):
        h.update(d.encode("utf-8", "replace"))
        try:
            st = os.stat(d)
            h.update(f"{st.st_mtime_ns}:{st.st_ino}:{st.st_size}".encode())
        except OSError as exc:
            h.update(f"missing:{exc}".encode())
        for sentinel_name in (
            ".MATERIALIZE_DONE",
            ".SDK_CACHE_SYNC_DONE",
            "PREPARE_MANIFEST.json",
        ):
            sentinel = os.path.join(d, sentinel_name)
            try:
                st = os.stat(sentinel)
                h.update(sentinel.encode("utf-8", "replace"))
                h.update(f"{st.st_mtime_ns}:{st.st_size}".encode())
            except OSError:
                pass
    formal_cfg = os.environ.get("FORMAL_CFG", "").strip()
    if formal_cfg:
        for rel in (
            "formal_merged_view/.MATERIALIZE_DONE",
            "formal_merged_view/.SDK_CACHE_SYNC_DONE",
            "PREPARE_MANIFEST.json",
            "dataset_info_formal_mix.local.yaml",
        ):
            p = os.path.join(formal_cfg, rel)
            try:
                st = os.stat(p)
                h.update(p.encode("utf-8", "replace"))
                h.update(f"{st.st_mtime_ns}:{st.st_size}".encode())
            except OSError:
                pass
    return h.hexdigest()


def load_partition_maps(
    column_dirs: Iterable[str],
) -> Optional[Tuple[Dict[str, str], Set[str]]]:
    if not _env_on("FORMTRAIN_EXPORTED_PARTITION_CACHE", default=True):
        return None
    if os.environ.get("FORMTRAIN_FORCE_REFRESH_PARTITION_CACHE", "").strip() in {
        "1",
        "true",
        "yes",
    }:
        return None
    key = partition_cache_fingerprint(column_dirs)
    path = _runtime_cache_root(
        "FORMTRAIN_EXPORTED_PARTITION_CACHE_DIR",
        "exported_partition_cache",
    ) / f"{key}.pkl"
    if not path.is_file():
        return None
    try:
        with path.open("rb") as f:
            payload = pickle.load(f)
        mapping = payload.get("dataset_name_to_partition_path")
        validated = payload.get("validated_dataset_names")
        if not isinstance(mapping, dict) or not isinstance(validated, (set, list)):
            return None
        validated_set = set(validated)
        logger.info(
            "[formtrain_cache] partition map HIT %s (%d partitions, %d validated)",
            path,
            len(mapping),
            len(validated_set),
        )
        return mapping, validated_set
    except Exception as exc:
        logger.warning("[formtrain_cache] partition map load failed: %s", exc)
        return None


def save_partition_maps(
    column_dirs: Iterable[str],
    mapping: Dict[str, str],
    validated: Set[str],
) -> None:
    if not _env_on("FORMTRAIN_EXPORTED_PARTITION_CACHE", default=True):
        return
    key = partition_cache_fingerprint(column_dirs)
    path = _runtime_cache_root(
        "FORMTRAIN_EXPORTED_PARTITION_CACHE_DIR",
        "exported_partition_cache",
    ) / f"{key}.pkl"
    tmp = path.with_name(
        f".{path.name}.tmp.{os.getpid()}.{threading.get_ident()}"
    )
    payload = {
        "version": 1,
        "dataset_name_to_partition_path": dict(mapping),
        "validated_dataset_names": set(validated),
        "saved_at": time.time(),
    }
    try:
        with tmp.open("wb") as f:
            pickle.dump(payload, f, protocol=pickle.HIGHEST_PROTOCOL)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp, path)
    except Exception as exc:
        logger.warning("[formtrain_cache] partition map save failed: %s", exc)
        try:
            tmp.unlink(missing_ok=True)
        except TypeError:
            if tmp.exists():
                tmp.unlink()
        except Exception:
            pass


def _dataset_info_cache_path(yaml_path: str) -> Path:
    abspath = os.path.abspath(yaml_path)
    st = os.stat(abspath)
    h = hashlib.sha256()
    h.update(abspath.encode("utf-8", "replace"))
    h.update(f"{st.st_mtime_ns}:{st.st_size}".encode())
    storage = os.environ.get("MBDATASETCENTER_PATH") or os.environ.get(
        "QWEN35_MBDATASETCENTER_PATH", ""
    )
    if not storage:
        formal_cfg = os.environ.get("FORMAL_CFG", "").strip()
        if formal_cfg:
            storage = os.path.join(formal_cfg, "storage_setting.formal.yaml")
    if storage and os.path.isfile(storage):
        sst = os.stat(storage)
        h.update(os.path.abspath(storage).encode("utf-8", "replace"))
        h.update(f"{sst.st_mtime_ns}:{sst.st_size}".encode())
    return (
        _runtime_cache_root(
            "FORMTRAIN_DATASET_INFO_CACHE_DIR",
            "dataset_info_cache",
        )
        / f"{h.hexdigest()}.pkl"
    )


def apply_dataset_info_yaml_cache_patch() -> None:
    """Patch ``DatasetInfoYaml.load_dataset_info_yaml`` with pickle memoization."""
    global _DATASET_INFO_PATCH_APPLIED, _ORIGINAL_LOAD_DATASET_INFO_YAML
    if _DATASET_INFO_PATCH_APPLIED:
        return
    if not _env_on("FORMTRAIN_DATASET_INFO_CACHE", default=True):
        return

    from modelbest_audio_dataset.core.dataloader.dataset_info_yaml import (
        DatasetInfoYaml,
    )

    _ORIGINAL_LOAD_DATASET_INFO_YAML = DatasetInfoYaml.load_dataset_info_yaml.__func__

    def cached_load(cls, yaml_path: str):
        if os.environ.get("OMNI_DATALOADER") != "1":
            return _ORIGINAL_LOAD_DATASET_INFO_YAML(cls, yaml_path)
        cache_path = _dataset_info_cache_path(yaml_path)
        if (
            os.environ.get("FORMTRAIN_FORCE_REFRESH_DATASET_INFO_CACHE", "").strip()
            not in {"1", "true", "yes"}
            and cache_path.is_file()
        ):
            try:
                t0 = time.time()
                with cache_path.open("rb") as f:
                    obj = pickle.load(f)
                return obj
            except Exception as exc:
                logger.warning(
                    "[formtrain_cache] dataset_info load failed (%s); rebuilding",
                    exc,
                )
        t0 = time.time()
        obj = _ORIGINAL_LOAD_DATASET_INFO_YAML(cls, yaml_path)
        tmp = cache_path.with_name(
            f".{cache_path.name}.tmp.{os.getpid()}.{threading.get_ident()}"
        )
        try:
            with tmp.open("wb") as f:
                pickle.dump(obj, f, protocol=pickle.HIGHEST_PROTOCOL)
                f.flush()
                os.fsync(f.fileno())
            os.replace(tmp, cache_path)
        except Exception as exc:
            logger.warning("[formtrain_cache] dataset_info save failed: %s", exc)
            try:
                if tmp.exists():
                    tmp.unlink()
            except Exception:
                pass
        return obj

    cached_load._formtrain_dataset_info_cache_patch = True
    DatasetInfoYaml.load_dataset_info_yaml = classmethod(cached_load)
    _DATASET_INFO_PATCH_APPLIED = True
    logger.info("[formtrain_cache] DatasetInfoYaml.load_dataset_info_yaml patched")
