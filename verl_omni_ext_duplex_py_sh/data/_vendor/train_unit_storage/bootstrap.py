"""可选 monkey-patch：让 `CustomAudioPackerV3` 在处理 exported sstable 时按
sample 把 `doc.usage` / `doc.dataset_info.name` 同步成 envelope 里的原始值。

为什么需要？
- iterator 只能 mutate `column_data_trace_info`（影响 `doc.udd.trace_info`），
  但 `doc.usage` 来自 dataset_info_audio.yaml 的固定字段，iterator 改不到。
- packer / processor 大量读取 `doc.usage`（has_usage_mode(doc.usage, ...)）做
  路由，必须按 sample 设置正确值。

实现：把 `CustomAudioPackerV3.__call__` 包一层，进入时若 `doc.udd.trace_info`
是从 exported 路径来的，就把 trace_info 上的字段同步到 `doc` 本身。

触发：默认关，需要显式 `apply_exported_packer_patch()` 或环境变量
`EXPORT_PACKER_PATCH=1`。`sitecustomize` 已经在 EXPORT_BOOTSTRAP=1 时 import
本模块，把 patch 自动打上。
"""

from __future__ import annotations

import logging
import os
from typing import Optional

logger = logging.getLogger(__name__)

_PATCH_APPLIED = False


def apply_exported_packer_patch() -> None:
    """对 `CustomAudioPackerV3.__call__` 打 monkey-patch。

    幂等：多次调用只生效一次。
    """
    global _PATCH_APPLIED
    if _PATCH_APPLIED:
        return

    try:
        from multimodal_common.dataset.audio.mb_audio_dataset_v3.packer import (
            CustomAudioPackerV3,
        )
    except Exception as exc:
        logger.warning(f"[exported_patch] cannot import CustomAudioPackerV3: {exc}")
        return

    original_call = CustomAudioPackerV3.__call__

    # 注意：iterator 在 yield 前会把 trace_info.dataset_group / usage 等改成
    # 原始值（不再是 "exported_train_unit"），所以**不能**靠 trace_info 字段判
    # 是否是 exported 样本。
    # 另：doc.dataset_info.name 实际上是 ckpt_name（很长一串），不等于 YAML 里的
    # dataset_name；但 doc.dataset_info.path 等于 storage_setting 里
    # `column_dirs/<dataset_name>` —— os.path.basename 就是真正的数据集名。
    #
    # 识别策略（按优先级）：
    # 1. 如果显式设置了 EXPORT_DATASET_NAMES（逗号分隔白名单），就用白名单
    # 2. 否则按前缀匹配：basename 以 EXPORT_DATASET_NAME_PREFIX（默认 "exported_"）开头
    import os as _os
    _explicit = _os.environ.get("EXPORT_DATASET_NAMES", "").strip()
    if _explicit:
        exported_dataset_names = set(n.strip() for n in _explicit.split(",") if n.strip())
        _prefix_mode = False
    else:
        exported_dataset_names = set()
        _prefix_mode = True
        _name_prefix = _os.environ.get("EXPORT_DATASET_NAME_PREFIX", "exported_")

    try:
        from multimodal_common.utils.drop_stats import record_event as _m6_boot_event
    except Exception:  # noqa: BLE001
        def _m6_boot_event(*_a, **_k):
            pass

    _fail_open = _os.environ.get("OMNI_DATALOADER") != "1" or _os.environ.get("EXPORT_PATCH_FAIL_OPEN", "").strip().lower() in {
        "1", "true", "yes", "on"}

    def _boot_failopen(tag: str, detail: str = "") -> None:
        '记一次 export patch 的降级点；默认 fail-closed。'
        if _os.environ.get("OMNI_DATALOADER") != "1":
            return
        _m6_boot_event("export_patch_failopen:%s" % tag)
        if _fail_open:
            logger.warning(
                "[exported_patch] fail-open(%s): %s "
                "（EXPORT_PATCH_FAIL_OPEN=1 生效中；去掉它即恢复 fail-closed）",
                tag, detail)
            return
        raise RuntimeError(
            "[exported_patch] failed to restore exported sample usage/dataset "
            "identity: %s. %s "
            "usage 决定 system prompt 与 processor 路由，带着未还原的 usage 继续跑"
            "会让训练数据静默偏离 GPU 基线（tiny 此处同样 raise）。"
            "确需先跑通可设 EXPORT_PATCH_FAIL_OPEN=1 退回只计数。"
            % (tag, detail)
        )

    def _is_exported_doc(doc) -> bool:
        try:
            ds_info = getattr(doc, "dataset_info", None)
            if ds_info is None:
                _boot_failopen("dataset_info_none", "doc.dataset_info is None")
                return False
            path = getattr(ds_info, "path", None)
            if path is None:
                _boot_failopen("path_none", "doc.dataset_info.path is None")
                return False
            basename = _os.path.basename(str(path).rstrip("/"))
            if _prefix_mode:
                return basename.startswith(_name_prefix)
            return basename in exported_dataset_names
        except RuntimeError:
            if _os.environ.get("OMNI_DATALOADER") == "1":
                raise
            return False
        except Exception as exc:  # noqa: BLE001
            _boot_failopen("is_exported_doc_raised",
                           "%s: %s" % (type(exc).__name__, exc))
            return False

    def patched_call(self, doc=None):
        if doc is not None and _is_exported_doc(doc):
            try:
                tinfo = doc.udd.trace_info if getattr(doc, "udd", None) is not None else None
                if tinfo is not None:
                    # 1) doc.usage ← envelope 里的原始 usage（packer/processor 主依赖）
                    new_usage = getattr(tinfo, "usage", None)
                    if new_usage:
                        doc.usage = new_usage
                    # 2) doc.dataset_info.name ← 原始 dataset_name（仅用于 logging / ds_name；
                    #    不改 path 否则会破坏 SDK 的 partition 查找）
                    ds_info = getattr(doc, "dataset_info", None)
                    if ds_info is not None:
                        orig_dataset_name = getattr(tinfo, "dataset_name", None)
                        if orig_dataset_name:
                            try:
                                ds_info.name = orig_dataset_name
                            except Exception:
                                pass
            except Exception as exc:  # noqa: BLE001
                logger.debug(f"[exported_patch] sync doc.usage failed: {exc}")
                _boot_failopen("sync_usage_failed",
                               "%s: %s" % (type(exc).__name__, exc))

        yield from original_call(self, doc)

    CustomAudioPackerV3.__call__ = patched_call
    _PATCH_APPLIED = True
    logger.info("[exported_patch] CustomAudioPackerV3.__call__ patched for exported sstable")


def maybe_apply_from_env() -> None:
    """`EXPORT_PACKER_PATCH=1` 或 `EXPORT_BOOTSTRAP=1` 时自动打 patch。"""
    flag = os.environ.get("EXPORT_PACKER_PATCH", "")
    if not flag:
        flag = os.environ.get("EXPORT_BOOTSTRAP", "")
    if flag.lower() in ("1", "true", "on", "yes"):
        apply_exported_packer_patch()
        try:
            from train_unit_storage.startup_caches import (
                apply_dataset_info_yaml_cache_patch,
            )

            apply_dataset_info_yaml_cache_patch()
        except Exception as exc:  # noqa: BLE001
            logger.warning(
                "[formtrain_cache] dataset_info cache patch skipped: %s", exc
            )


# 当 train_unit_storage 被 import 时（典型路径：sitecustomize 在 EXPORT_BOOTSTRAP=1
# 时 import train_unit_storage，进而触发本模块），自动按环境变量决定是否打 patch。
maybe_apply_from_env()
