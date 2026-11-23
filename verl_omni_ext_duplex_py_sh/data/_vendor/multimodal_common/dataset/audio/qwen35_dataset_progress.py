'/ M7-2：Qwen3.5 数据集游标的**两阶段提交**账本（收据机制）。'

from __future__ import annotations

import hashlib
import threading
from collections import OrderedDict

from multimodal_common.dataset.audio.qwen35_materialization_contract import (
    DATASET_COMMIT_TOKEN_FIELD,
    DATASET_PROGRESS_SCHEMA,
    read_fanout_identity,
    receipt_fingerprint,
)


QWEN35_DATASET_COMMIT_TOKENS_FIELD = "_qwen35_dataset_commit_tokens"

QWEN35_DATASET_PROGRESS_DIGEST_ALGORITHM = "sha256-chain-v1"
QWEN35_DATASET_PROGRESS_INITIAL_DIGEST = bytes(32)


def advance_dataset_progress_digest(state: bytes, token: str) -> bytes:
    '把一个 token 追加进提交摘要链。'
    if not isinstance(state, bytes) or len(state) != 32:
        raise RuntimeError("Qwen3.5 dataset digest state must be 32 bytes")
    return hashlib.sha256(
        b"formtrain.qwen35_dataset_progress.sha256-chain-v1\0"
        + state
        + str(token).encode("utf-8")
        + b"\n"
    ).digest()


class Qwen35DatasetProgressLedger:
    '一个数据源的收据账本。线程安全（SDK 的 prefetch 线程会并发进来）。'

    def __init__(self, *, dataset_name, rank, advance_cursor, enabled):
        if not callable(advance_cursor):
            raise RuntimeError("advance_cursor must be callable")
        self.dataset_name = str(dataset_name)
        self.rank = int(rank)
        self._advance_cursor = advance_cursor
        self.enabled = bool(enabled)

        self._prefix = (
            f"qwen35-progress:{self.rank}:"
            + hashlib.sha256(self.dataset_name.encode("utf-8")).hexdigest()[:16]
            + ":"
        )
        self._lock = threading.Lock()
        self._next_sequence = 0
        self._pending = OrderedDict()
        self._groups = OrderedDict()
        self._issued = 0
        self._committed = 0
        self._filtered = 0
        self._committed_digest_state = QWEN35_DATASET_PROGRESS_INITIAL_DIGEST
        self._tokens_by_key = {}
        self._key_by_token = {}
        self._claimed_tokens = set()

    def issue(self, sample_idx, *, key=None):
        '登记一张投机收据，**不推进游标**。返回 token；未启用时返回 None。'
        if not self.enabled:
            return None
        with self._lock:
            sequence = self._next_sequence
            self._next_sequence += 1
            token = f"{self._prefix}{sequence:020d}"
            if token in self._pending:
                raise RuntimeError(
                    f"duplicate Qwen3.5 dataset progress token: {token}"
                )
            group_id, child_index, group_size = read_fanout_identity(
                sample_idx, default_group_id=token
            )
            fingerprint = receipt_fingerprint(sample_idx)
            group = self._groups.get(group_id)
            if group is None:
                group = {
                    "expected_children": group_size,
                    "receipt_fingerprint": fingerprint,
                    "tokens_by_child": OrderedDict(),
                    "sdk_already_advanced": False,
                }
                self._groups[group_id] = group
            if (
                int(group["expected_children"]) != group_size
                or group["receipt_fingerprint"] != fingerprint
                or child_index in group["tokens_by_child"]
            ):
                raise RuntimeError(
                    "inconsistent/duplicate Qwen3.5 materialization fan-out "
                    f"group: group={group_id}, child={child_index}, "
                    f"count={group_size}"
                )
            self._pending[token] = {
                "indexes": sample_idx["indexes"],
                "last_sample": sample_idx["last_sample"],
                "sdk_already_advanced": bool(group.get("sdk_already_advanced", False)),
                "materialization_group_id": group_id,
                "materialization_group_size": group_size,
                "materialization_child_index": child_index,
                "trainer_consumed": False,
                "trainer_outcome": None,
            }
            group["tokens_by_child"][child_index] = token
            self._issued += 1
            sample_idx[DATASET_COMMIT_TOKEN_FIELD] = token
            if key is not None:
                key = str(key)
                self._tokens_by_key.setdefault(key, []).append(token)
                self._key_by_token[token] = key
            return token

    def _commit(self, tokens, *, outcome):
        """逐字移植 tiny `mb_audio_dataset_v3.py:1481-1583` `_commit_dataset_progress`。"""
        if not self.enabled:
            if tokens:
                raise RuntimeError(
                    "deferred dataset progress was requested for a "
                    "non-native audio source"
                )
            return 0
        normalized = [str(token) for token in tokens]
        if len(normalized) != len(set(normalized)):
            raise RuntimeError(
                "duplicate Qwen3.5 dataset progress token in one commit"
            )
        with self._lock:
            unknown = [
                token
                for token in normalized
                if (
                    token not in self._pending
                    or self._pending[token].get("trainer_consumed", False)
                )
            ]
            if unknown:
                raise RuntimeError(
                    "unknown/already committed Qwen3.5 dataset progress "
                    f"token(s): {unknown[:4]}"
                )
            affected_groups = OrderedDict()
            for token in normalized:
                payload = self._pending[token]
                payload["trainer_consumed"] = True
                payload["trainer_outcome"] = outcome
                affected_groups[payload["materialization_group_id"]] = None

            for group_id in affected_groups:
                group = self._groups.get(group_id)
                if group is None:
                    raise RuntimeError(
                        "Qwen3.5 materialization progress group disappeared: "
                        f"{group_id}"
                    )
                tokens_by_child = group["tokens_by_child"]
                expected = int(group["expected_children"])
                if len(tokens_by_child) < expected:
                    continue
                if len(tokens_by_child) != expected or tuple(tokens_by_child) != tuple(
                    range(expected)
                ):
                    raise RuntimeError(
                        "Qwen3.5 materialization fan-out group is malformed: "
                        f"group={group_id}, children={tuple(tokens_by_child)}, "
                        f"expected={expected}"
                    )
                group_tokens = tuple(tokens_by_child.values())
                payloads = [self._pending[t] for t in group_tokens]
                if not all(p.get("trainer_consumed", False) for p in payloads):
                    continue
                advanced = {bool(p.get("sdk_already_advanced", False)) for p in payloads}
                if len(advanced) != 1:
                    raise RuntimeError(
                        "Qwen3.5 fan-out receipt is partially SDK-advanced: "
                        f"group={group_id}"
                    )
                if advanced == {False}:
                    first = payloads[0]
                    self._advance_cursor(first["indexes"], first["last_sample"])
                for group_token, payload in zip(group_tokens, payloads):
                    del self._pending[group_token]
                    self._claimed_tokens.discard(group_token)
                    self._committed += 1
                    if payload["trainer_outcome"] == "filtered":
                        self._filtered += 1
                    self._committed_digest_state = advance_dataset_progress_digest(
                        self._committed_digest_state, group_token
                    )
                    mapped_key = self._key_by_token.pop(group_token, None)
                    if mapped_key is not None:
                        queue = self._tokens_by_key.get(mapped_key)
                        if queue is not None:
                            if group_token in queue:
                                queue.remove(group_token)
                            if not queue:
                                del self._tokens_by_key[mapped_key]
                del self._groups[group_id]
        return len(normalized)

    def prepare(self, tokens):
        '校验一组收据但**不动游标**（tiny `:1845-1870` `prepare_dataset_progress`）。'
        normalized = tuple(str(token) for token in tokens)
        if len(normalized) != len(set(normalized)):
            raise RuntimeError(
                "duplicate Qwen3.5 dataset progress token in one prepare"
            )
        with self._lock:
            unknown = [
                token
                for token in normalized
                if (
                    token not in self._pending
                    or self._pending[token].get("trainer_consumed", False)
                )
            ]
        if unknown:
            raise RuntimeError(
                "unknown/already committed Qwen3.5 dataset progress "
                f"token(s) during prepare: {unknown[:4]}"
            )
        return normalized

    def commit_trainer_consumed(self, tokens):
        """样本真正进了 optimizer（tiny `:1872-1876`）。"""
        return self._commit(tokens, outcome="optimizer")

    def commit_filtered(self, token):
        '样本被**确定性过滤**（tiny `:1885-1889`）。'
        return self._commit([token], outcome="filtered")

    def owns(self, token):
        """token 是否属于本数据源（tiny `:1878-1879`，靠前缀判断）。"""
        return str(token).startswith(self._prefix)

    def has_pending(self, token):
        with self._lock:
            return str(token) in self._pending

    def diag_dangling_probe(self, *, limit=3):
        '的只读探针：判断收据是不是**静默悬空**了。'
        with self._lock:
            return {
                "issued": int(self._issued),
                "committed": int(self._committed),
                "filtered": int(self._filtered),
                "pending": len(self._pending),
                "key_sample": [str(k) for k in list(self._tokens_by_key)[:int(limit)]],
            }

    def snapshot(self):
        with self._lock:
            return self._snapshot_locked()

    def _snapshot_locked(self):
        """逐字移植 tiny `mb_audio_dataset_v3.py:972-1021` `_progress_snapshot_locked`。"""
        pending_tokens = tuple(self._pending)
        pending_digest = hashlib.sha256(
            ("\n".join(pending_tokens) + ("\n" if pending_tokens else "")).encode("utf-8")
        ).hexdigest()
        return {
            "schema": DATASET_PROGRESS_SCHEMA,
            "dataset_name": self.dataset_name,
            "rank": int(self.rank),
            "next_sequence": int(self._next_sequence),
            "issued": int(self._issued),
            "committed": int(self._committed),
            "committed_filtered": int(self._filtered),
            "committed_optimizer": int(self._committed - self._filtered),
            "pending": len(pending_tokens),
            "pending_trainer_consumed": sum(
                bool(self._pending[token].get("trainer_consumed", False))
                for token in pending_tokens
            ),
            "pending_materialization_groups": len(self._groups),
            "pending_digest": pending_digest,
            "pending_sdk_already_advanced": sum(
                bool(self._pending[token].get("sdk_already_advanced", False))
                for token in pending_tokens
            ),
            "committed_digest": self._committed_digest_state.hex(),
            "digest_algorithm": QWEN35_DATASET_PROGRESS_DIGEST_ALGORITHM,
        }

    def tokens_for_keys(self, keys, *, claim=False):
        '把 batch 带回来的 `data` 翻成 token 列表（见模块 docstring 第三节）。'
        if not self.enabled:
            return []
        with self._lock:
            taken = {}
            out = []
            for key in keys:
                key = str(key)
                queue = [t for t in self._tokens_by_key.get(key, ())
                         if t in self._pending
                         and not self._pending[t]["trainer_consumed"]
                         and (not claim or t not in self._claimed_tokens)]
                offset = taken.get(key, 0)
                if offset < len(queue):
                    out.append(queue[offset])
                    taken[key] = offset + 1
            if claim:
                self._claimed_tokens.update(out)
            return out

    def pending_tokens_for_keys_absent(self, seen_keys):
        '已登记、但 key **没有**出现在 seen_keys 里的 token（= 还在飞或已被 worker 丢掉）。'
        seen = {str(k) for k in seen_keys}
        with self._lock:
            return [
                token
                for key, queue in self._tokens_by_key.items()
                for token in queue
                if key not in seen and token in self._pending
            ]


__all__ = (
    "QWEN35_DATASET_COMMIT_TOKENS_FIELD",
    "QWEN35_DATASET_PROGRESS_DIGEST_ALGORITHM",
    "QWEN35_DATASET_PROGRESS_INITIAL_DIGEST",
    "advance_dataset_progress_digest",
    "Qwen35DatasetProgressLedger",
)
