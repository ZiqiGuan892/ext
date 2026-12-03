"""One policy-generated causal prefix per B800 rollout group."""

import asyncio
from contextlib import asynccontextmanager
from contextvars import ContextVar
from uuid import uuid4


_active_group = ContextVar("scheme01_prefix_group", default=None)


class _PrefixGroup:
    def __init__(self, size):
        if type(size) is not int or size < 1:
            raise ValueError("B800 group size must be positive")
        self.size = size
        self.identity = None
        self.task = None

    async def get(self, identity, generate):
        # No await between checking and assigning. Sibling tasks belong to
        # this same event loop, even when they route to different replicas.
        if self.task is None:
            self.identity = identity
            self.task = asyncio.create_task(generate())
        elif identity != self.identity:
            raise ValueError("B800 group members have different sample, waveform, boundary or policy")
        return await asyncio.shield(self.task)


@asynccontextmanager
async def group_prefix_scope(size):
    group = _PrefixGroup(size)
    token = _active_group.set(group)
    try:
        yield group
    finally:
        _active_group.reset(token)
        if group.task is not None:
            if not group.task.done():
                group.task.cancel()
            await asyncio.gather(group.task, return_exceptions=True)


def current_prefix_group():
    group = _active_group.get()
    if group is None:
        raise RuntimeError("B800 aligned sampling requires a group owned by the duplex TQ worker")
    return group


async def generate_continuation(request_id, meta, generate):
    """Use independent native sessions for the reference and every G1/G8 continuation."""
    group = current_prefix_group()

    async def generate_prefix():
        prefix_id = uuid4().hex
        prefix_meta = dict(meta, scheme01_prefix_only=True, member=0, scheme01_group_size=group.size,
                           scheme01_cache_id=prefix_id, waveform_sha256=prefix_id)
        output = await generate(prefix_id, prefix_meta)
        return output.extra_fields["scheme01_prefix_record"]

    reference = await group.get(prefix_identity(meta), generate_prefix)
    return await generate(request_id, dict(meta, scheme01_group_size=group.size, scheme01_prefix_record=reference))


def prefix_identity(meta):
    source = meta["scheme01_source"]
    version = meta.get("scheme01_validation_step")
    if version is None:
        version = int(meta["global_steps"]) - 1
    return (source["sample_id"], source["pcm_sha256"], int(source["shared_prefix_units"]), int(version))


def prefix_units(timeline, count, *, replayed):
    """Keep only actual sampler and model-input evidence needed across replicas."""
    if count < 1 or len(timeline) < count:
        raise ValueError("B800 prefix ended before the causal boundary")
    units = []
    for index, row in enumerate(timeline[:count]):
        receipt = row.scheme01_unit
        if row.unit_idx != index or receipt["unit_index"] != index:
            raise ValueError(f"B800 prefix unit order differs at {index}")
        actions = receipt.get("actions")
        if not isinstance(actions, list) or not actions or len(actions) != len(row.token_ids):
            raise ValueError(f"B800 prefix unit {index} lacks the native per-token sampler trace")
        raw = []
        for step, action in enumerate(actions):
            if action["step"] != step or action["unit_index"] != index or action["token_id"] != row.token_ids[step]:
                raise ValueError(f"B800 prefix receipt and generation differ at {index}:{step}")
            draw = action["raw_token_id"]
            if draw is not None and (type(draw) is not int or draw < 0):
                raise ValueError(f"Invalid B800 native draw at {index}:{step}")
            if draw is not None and bool(action.get("teacher_forced")) != replayed:
                raise ValueError(f"Unexpected B800 teacher-forcing status at {index}:{step}")
            raw.append(draw)
        digest = receipt["encoder_input"].get("embedding_sha256")
        if not isinstance(digest, str) or len(digest) != 64:
            raise ValueError(f"B800 prefix unit {index} lacks its BF16 embedding fingerprint")
        units.append(dict(raw=raw, emitted=list(row.token_ids), inputs=list(receipt["input_ids"]), audio=digest))
    return units
