"""Make ModelBest chunk shuffling deterministic without global RNG writes."""

from __future__ import annotations

import math
import os
import random
from collections.abc import Iterator
from typing import Any


def private_random_range(
    start: int,
    stop: int | None = None,
    step: int | None = None,
    *,
    rng: random.Random,
) -> Iterator[int]:
    'Reproduce modelbest_sdk ``random_range`` with a private RNG.'

    if stop is None:
        start, stop = 0, start
    if step is None:
        step = 1
    maximum = int(math.ceil((stop - start) / step))
    if maximum == 0:
        return

    value = rng.randint(0, maximum)
    offset = rng.randint(0, maximum) * 2 + 1
    multiplier = 4 * (maximum // 4) + 1
    modulus = int(2 ** math.ceil(math.log2(maximum)))
    found = 0
    while found < maximum:
        if value < maximum:
            found += 1
            yield value * step + start
        value = (value * multiplier + offset) % modulus


def install_private_random_chunks() -> type[Any]:
    """Patch the vendored ranged dataset without modifying that dependency."""

    from modelbest_audio_dataset.modelbest_sdk_toolkits.ranged_dataloader import (
        ranged_prefetch_chunk_dataset as vendor,
    )

    dataset_class = vendor.RangedPrefetchChunkDataset
    if getattr(
        dataset_class.random_chunks,
        "_qwen35_private_rng_patch",
        False,
    ):
        return dataset_class

    def random_chunks(self: Any, epoch: int) -> Iterator[Any]:
        if os.environ.get("OMNI_DATALOADER") != "1":
            return random_chunks._qwen35_original(self, epoch)
        seed = (
            self.chunk_seed
            if self.chunk_seed is not None
            else self.context.seed
        )
        if (
            self.chunk_seed is not None
            and self.chunk_seed != self.context.seed
        ):
            vendor.logger.info(
                "[chunk_seed 覆盖] dataset=%s, chunk_seed=%s 覆盖了 "
                "context.seed=%s. 这会改变该 rank 内 chunk 的迭代顺序，"
                "但不影响 chunk 的分区（哪些 chunk 属于哪个 rank）。",
                self.dataset_info.path,
                self.chunk_seed,
                self.context.seed,
            )

        rng = random.Random(seed)
        world_size = self.context.world_size
        rank = self.context.rank
        num_workers, worker_id = vendor.get_worker_info()
        start_idx = self.dataset_info.row_range.start
        end_idx = self.dataset_info.row_range.end
        chunk_range = vendor.Range(
            start_idx,
            end_idx,
            self.chunk_size,
        )
        chunk_range = chunk_range.subrange(
            split=rank,
            nsplits=world_size,
        )
        chunk_range = chunk_range.subrange(
            split=worker_id,
            nsplits=num_workers,
        )
        starts = private_random_range(
            chunk_range.start,
            chunk_range.stop,
            chunk_range.step,
            rng=rng,
        )
        return (
            vendor.Chunk(
                epoch,
                start,
                min(start + self.chunk_size, end_idx),
            )
            for start in starts
        )

    random_chunks._qwen35_private_rng_patch = True
    random_chunks._qwen35_original = dataset_class.random_chunks
    dataset_class.random_chunks = random_chunks
    return dataset_class


__all__ = [
    "install_private_random_chunks",
    "private_random_range",
]
