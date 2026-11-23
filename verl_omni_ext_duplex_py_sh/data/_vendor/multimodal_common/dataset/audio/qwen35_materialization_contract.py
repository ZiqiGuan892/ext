'定型稿：Qwen3.5 物化/打包契约（**只定型，不实现**）。'

from __future__ import annotations

import hashlib
import pickle

FIELD_GROUP_ID = "_qwen35_materialization_group_id"
FIELD_CHILD_INDEX = "_qwen35_materialization_child_index"
FIELD_OUTPUT_COUNT = "_qwen35_materialization_output_count"

ITEM_FIELD_CHILD_INDEX = "qwen35_materialization_child_index"

DATASET_COMMIT_TOKEN_FIELD = "_qwen35_dataset_commit_token"

DATASET_PROGRESS_SCHEMA = "formtrain.qwen35_dataset_progress.v3"

GROUP_ID_IS_TASK_ID = True


def receipt_fingerprint(sample_idx) -> str:
    '同一 group 的所有 child 必须得到**同一个** fingerprint。'
    return hashlib.sha256(
        pickle.dumps(
            (sample_idx["indexes"], sample_idx["last_sample"]),
            protocol=4,
        )
    ).hexdigest()


def validate_fanout_identity(group_id, child_index, group_size) -> None:
    """校验 fan-out 三元组；非法即硬失败（tiny `:1427-1435` 同款）。"""
    if int(group_size) <= 0 or int(child_index) < 0 or int(child_index) >= int(group_size):
        raise RuntimeError(
            "invalid Qwen3.5 materialization fan-out identity: "
            f"group={group_id}, child={child_index}, count={group_size}"
        )


def read_fanout_identity(sample_idx, *, default_group_id=None):
    '从 sample_idx 读回三元组并校验。M7 可直接用它，避免两边各写一份解析。'
    group_id = str(sample_idx.get(FIELD_GROUP_ID, default_group_id))
    group_size = int(sample_idx.get(FIELD_OUTPUT_COUNT, 1))
    child_index = int(sample_idx.get(FIELD_CHILD_INDEX, 0))
    validate_fanout_identity(group_id, child_index, group_size)
    return group_id, child_index, group_size


def write_fanout_identity(sample_idx, *, group_id, child_index, output_count):
    """M6 物化层写入三元组（就地改 sample_idx，返回同一对象）。"""
    validate_fanout_identity(group_id, child_index, output_count)
    sample_idx[FIELD_GROUP_ID] = str(group_id)
    sample_idx[FIELD_CHILD_INDEX] = int(child_index)
    sample_idx[FIELD_OUTPUT_COUNT] = int(output_count)
    return sample_idx


class Qwen35NativeVisionError(RuntimeError):
    'native 视觉/物化不变式被破坏 —— **必须暴露**，不得当成可过滤的样本缺陷。'


FIELD_PREDICTED_LENGTH = "qwen35_packer_predicted_length"

LENGTH_STRATEGY_EXACT = "qwen35_materialize_first_exact"

FIELD_PREBUILT_ITEM = "_qwen35_prebuilt_item"

FIELD_ALLOW_OVERLENGTH = "_qwen35_allow_overlength_materialization"


def assert_predicted_length(item, actual_length) -> None:
    '② 的守卫：预测长度必须等于真实物化长度，不等即硬失败。'
    predicted = item.get(FIELD_PREDICTED_LENGTH)
    if predicted is None or int(predicted) != int(actual_length):
        raise ValueError(
            "native materialized length contract failed: "
            f"predicted={predicted}, actual={actual_length}"
        )


__all__ = (
    "Qwen35NativeVisionError",
    "FIELD_GROUP_ID", "FIELD_CHILD_INDEX", "FIELD_OUTPUT_COUNT",
    "ITEM_FIELD_CHILD_INDEX", "DATASET_COMMIT_TOKEN_FIELD",
    "DATASET_PROGRESS_SCHEMA", "GROUP_ID_IS_TASK_ID",
    "receipt_fingerprint", "validate_fanout_identity",
    "read_fanout_identity", "write_fanout_identity",
    "FIELD_PREDICTED_LENGTH", "LENGTH_STRATEGY_EXACT", "FIELD_PREBUILT_ITEM",
    "FIELD_ALLOW_OVERLENGTH", "assert_predicted_length",
)
