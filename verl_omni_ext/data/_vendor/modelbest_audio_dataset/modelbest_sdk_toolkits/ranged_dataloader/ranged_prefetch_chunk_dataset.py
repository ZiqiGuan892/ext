"""
文件名: ranged_prefetch_chunk_dataset.py
描述: 支持范围加载和分布式数据划分的预取数据集

================================================================================
核心概念
================================================================================

1. 数据划分机制（Strided Splitting）
   - 使用 Range.subrange() 进行跨步划分，而非连续划分
   - 示例：[0,1,2,3,4,5] 在 world_size=2 时划分为:
     - Rank 0: [0, 2, 4]（跨步取）
     - Rank 1: [1, 3, 5]（跨步取）
   - 两级划分：先按 world_size 划分，再按 num_workers 划分
   - 每个 rank 只能看到自己的数据子集，永远看不到其他 rank 的数据

2. chunk_size 必须是 2 的幂次
   - 原因：保证 checkpoint 在不同配置间兼容
   - 恢复 checkpoint 时，新旧 chunk_size 可能不同
   - 如果都是 2 的幂次，任意两个 chunk_size 必然满足整除关系
   - 示例：4→8 ✅, 8→4 ✅, 16→4 ✅（都能整除）

3. 自适应 chunk_size 调整
   - 当 num_chunks <= total_workers 时，自动缩小 chunk_size
   - 使用 `1 << (x.bit_length() - 1)` 向下取整为 2 的幂次
   - 确保每个 worker 都能分到至少一个 chunk

4. 小数据集限制
   - 当 dataset_length < total_workers 时，会 raise ValueError
   - 原因：某些 worker 分到 0 条数据，chunk_size 计算会出错
   - 已知问题：这会限制小数据集的使用，待修复

5. Epoch 和 Exhausted 机制
   - max_epoch=None 时，数据无限循环（永不 exhausted）
   - 各 rank 独立维护 epoch 状态，不需要全局同步
   - 分到数据少的 rank，epoch 推进更快，数据被重复采样更多次

================================================================================
使用示例
================================================================================

    context = DatasetContext(world_size=4, rank=0, num_workers=1)
    dataset_info = RangedDatasetInfo(
        path="path/to/sstable",
        max_epoch=3,
        row_range=RowRange(start=0, end=100)
    )
    dataset = RangedPrefetchChunkDataset(context, dataset_info)
    
    for data in dataset:
        # data 是 DetailedDoc 对象
        process(data)

================================================================================
已知限制（Known Limitations）
================================================================================

1. 小数据集 yield 不均衡问题（设计特性，不修复）

   现象：
   - 当 dataset_length 不能被 world_size 整除时，各 rank 分到的数据量不同
   - 分到数据少的 rank，其数据会被 yield 更多次
   
   示例（6 条数据，world_size=4，各 rank 迭代 12 次）：
   - Rank 0: 分到 [row_0, row_4]，每条 yield 6 次
   - Rank 2: 分到 [row_2]，这条 yield 12 次（2倍！）
   
   原因：
   - 各 rank 使用相同的 sampler seed，选中该数据集的次数相同
   - 但各 rank 分到的数据子集大小不同
   - 分到数据少的 rank，epoch 推进更快，数据重复更多
   
   为什么不修复（Scale 方案的 checkpoint 冲突）：
   - 修复方案是将数据集逻辑上放大若干倍（Scale），使各 rank 分到相同数据量
   - 但这会改变 index 语义，与 checkpoint 机制冲突
   - world_size 变化时，虚拟 index 无法正确映射
   - 权衡后决定保持当前行为，作为已知特性
   
   影响评估：
   - 小数据集通常用于测试/调试，不均衡影响可接受
   - 正式训练通常数据量大，不均衡比例很小
   - 通过 all_reduce 梯度同步，所有 rank 都能学到数据信息
   
   相关测试：
   - tests/.../ranged_dataloader/test_small_dataset_yield_imbalance.py

2. 小数据集 raise 限制（待修复）

   现象：当 total_workers > dataset_length 时，raise ValueError
   状态：待修复，见 test_small_dataset_edge_cases.py 中的 xfail 测试

================================================================================
相关测试
================================================================================

- tests/.../ranged_dataloader/test_small_dataset_yield_imbalance.py
  验证小数据集分布式场景下的 yield 不均衡问题

- tests/.../ranged_dataloader/test_small_dataset_edge_cases.py
  测试边界场景（total_workers > dataset_length 等）

最后更新: 2025-12-28
"""
from __future__ import annotations

import logging
from modelbest_sdk.dataset.prefetch_chunk_dataset import *
from modelbest_audio_dataset.modelbest_sdk_toolkits.ranged_dataloader.ranged_dataset_checkpoint import *

# 覆盖 SDK 的 logger，使用自己的 logger 以便控制日志级别
logger = logging.getLogger(__name__)


def format_path_for_logging(path: str) -> str:
    """
    压缩显示动态列组合的长路径
    
    策略：提取"列名"（最后一段前的那一段）并合并，保留数据集名称（公共后缀）
    
    输入: "/a/b/col1/dataset,/x/y/col2/dataset,/x/y/col3/dataset"
    输出: "/a/b/{col1,col2,col3}/dataset"
    
    Args:
        path: 可能是逗号分隔的多个路径
        
    Returns:
        压缩后的路径字符串
    """
    # 兜底：仅用于日志，不应因格式化问题导致崩溃
    try:
        if not path:
            return str(path)
        if ',' not in path:
            return path  # 单路径原样返回
        
        paths = [p.strip() for p in path.split(',') if p.strip()]
        if len(paths) <= 1:
            return path
        
        # 找公共后缀（数据集名称），截断到第一个 /
        suffix_reversed = os.path.commonprefix([p[::-1] for p in paths])
        suffix = suffix_reversed[::-1]
        suffix = suffix[suffix.find('/'):] if '/' in suffix else ''
        
        # 提取"列名"：去掉后缀后的最后一个路径段
        columns: list[str] = []
        base_prefix = ''  # 用第一个路径作为模板前缀
        
        for i, p in enumerate(paths):
            without_suffix = p[:-len(suffix)] if suffix else p
            parts = without_suffix.rstrip('/').split('/')
            if parts:
                col = parts[-1]
                if col and col not in columns:
                    columns.append(col)
                if i == 0:
                    # 取第一个路径的前缀作为模板
                    base_prefix = '/'.join(parts[:-1])
        
        # 格式化
        if len(columns) == 1:
            columns_str = columns[0]
        else:
            columns_str = f"{{{','.join(columns)}}}"
        
        return f"{base_prefix}/{columns_str}{suffix}"
    except Exception:
        # 格式化失败时返回原始路径
        return str(path) if path else ''


class RangedPrefetchChunkDataset(torch.utils.data.IterableDataset):
    """
    支持范围加载和分布式数据划分的可迭代数据集。
    
    核心特性:
    1. 支持 row_range 指定加载范围（只加载数据集的一部分）
    2. 支持分布式训练（按 world_size 和 num_workers 划分数据）
    3. 支持 checkpoint 保存和恢复（跨配置兼容）
    4. 异步预取（后台线程预加载数据，减少 IO 等待）
    
    数据划分说明:
    - 每个 rank 只能看到固定的数据子集
    - 划分方式是跨步取（strided），不是连续取
    - 小数据集时，部分 rank 可能分到更少的数据
    - 分到数据少的 rank，其数据会被 yield 更多次（epoch 推进更快）
    
    Attributes:
        context: DatasetContext，包含 world_size, rank, seed 等
        path: 数据集路径（SStable 格式）
        max_epoch: 最大 epoch 数，None 表示无限循环
        chunk_size: 预取单位大小（必须是 2 的幂次）
        exhausted: 是否已耗尽（受 max_epoch 控制）
        used: Used 对象，跟踪已处理的数据
    """
    def __init__(
        self,
        context: DatasetContext,
        dataset_info: RangedDatasetInfo,
        prefetch_chunk_cnt=2,
        chunk_size=1024,
        dp_group=None,
        cache_size=500 * 1024 * 1024,
        allow_empty_partition: bool = False,
        chunk_seed: int = None,
        **kwargs
    ):
        """
        Args:
            context: 分布式上下文
            dataset_info: 数据集配置
            prefetch_chunk_cnt: 预取 chunk 数量
            chunk_size: chunk 大小（必须是 2 的幂次）
            dp_group: 数据并行组（用于广播加速）
            cache_size: 缓存大小
            allow_empty_partition: 是否允许空分区。
                当 total_workers > dataset_length 时：
                - False（默认）：raise ValueError（向后兼容）
                - True：允许空分区，发出警告，某些 rank 分到 0 条数据
            chunk_seed: chunk 迭代顺序的 seed（默认使用 context.seed）。
                分离此 seed 可以在 resume 时改变 chunk 顺序，同时保持 sampler 顺序不变。
        """
        self.context = context
        self.chunk_seed = chunk_seed  # None 时使用 context.seed
        self.path = dataset_info.path
        self.max_epoch = dataset_info.max_epoch
        self.proto_type = dataset_info.proto_type
        self.usage = dataset_info.usage
        self.dataset_info = dataset_info
        self.prefetch_chunk_cnt = prefetch_chunk_cnt
        self.chunk_size = chunk_size
        self.use_dp_group = True if dp_group else False
        self.num_workers = max(1, self.context.num_workers)
        self.cache_size = cache_size
        self.allow_empty_partition = allow_empty_partition

        self.cache = None
        self.exhausted = False
        self.used = Used()
        self._is_empty_partition = False  # 当前 rank 是否分到空 partition
        # 空位置集合：记录所有 doc 都不 yield 的 chunk 位置
        # 这些位置在后续 epoch 中会被跳过（跨 epoch 过滤）
        # 注意：普通 done 的 chunk 不在此集合中，只在同 epoch 内跳过
        self._empty_positions: set[tuple[int, int]] = set()
        # 有产出的 chunk 集合：用于检测空 chunk
        # 当 chunk 完成时，如果不在此集合中，说明是空 chunk
        self._chunks_with_yield: set[Chunk] = set()

        self.is_twin_mbtable = False
        self.kwargs = kwargs

        if not self.use_dp_group:
            self.init_from_local()

    def init_from_local(self):
        logger.debug(
            f"[{time.strftime('%Y-%m-%d %H:%M:%S')}] Initializing dataset {self.path}")
        self.is_dir = os.path.isdir(self.path)
        if self.is_dir:
            assert_path_exists(self.path)
            self.mbtable_partition = MbTablePartition(self.path)
            self.set_length(self.mbtable_partition.get_total_count())
        else:
            if self.use_dp_group:
                assert self.is_dir, "dataset must be a directory to use dp_group broadcast acceleration"
            if os.path.exists(self.path):
                self.mbtable = MbTable(self.path)
                self.set_length(len(self.mbtable))
            elif self.proto_type == ZIP:
                print(f'{self.path} is zip format, make sure you implement udd')
                path_list = self.path.split(",")
                self.mbtable_partition_zip = [
                    MbTablePartition(path) for path in path_list]
                self.set_length(
                    self.mbtable_partition_zip[0].get_total_count())
            else:
                print(f'{self.path} not found, trying single twin table format')
                self.twin_mbtable = TwinMbTable(self.path)
                self.set_length(len(self.twin_mbtable))
                self.is_twin_mbtable = True

        self.chunk_size, self.num_chunks = self.safe_chunk_size(
            self.chunk_size)
        logger.debug(
            f"[{time.strftime('%Y-%m-%d %H:%M:%S')}] Initialized dataset {self.path}")

    def set_length(self, total_length: int) -> None:
        self._total_length = total_length
        if self.dataset_info.row_range is not None:
            if self.dataset_info.row_range.end > self._total_length:
                raise ValueError(
                    f"dataset {self.path} has {self._total_length} rows, but the row range is {self.dataset_info.row_range}")
            self._length = self.dataset_info.row_range.total_num_rows
        else:
            self._length = self._total_length

    def init_from_broadcast(self, broadcast_data):
        logger.debug(
            f"[{time.strftime('%Y-%m-%d %H:%M:%S')}] Initializing dataset from broadcast {self.path}")
        self.is_dir = True
        self.mbtable_partition = MbTablePartition.from_broadcast_data(
            broadcast_data)
        self.set_length(self.mbtable_partition.get_total_count())
        self.chunk_size, self.num_chunks = self.safe_chunk_size(
            self.chunk_size)
        logger.debug(
            f"[{time.strftime('%Y-%m-%d %H:%M:%S')}] Initialized dataset from broadcast {self.path}")

    def __len__(self):
        return self._length

    def get_chunk_data(self, chunk, cache_size):
        assert isinstance(chunk, Chunk)
        start_index = chunk.current
        max_iter = chunk.stop - chunk.current
        ret = []
        total_size = 0
        chunk_current = None
        # print(f"start_index: {start_index}, max_iter: {max_iter}")
        if self.is_dir:
            with MbTablePartitionIterator(self.mbtable_partition, start_index, max_iter) as iter:
                for i, record in enumerate(iter):
                    if len(record) > LARGE_RECORD_SIZE:
                        print(
                            f"RECORD TOO LARGE! {chunk}: {start_index + i} size {len(record)} Bytes is larger than {LARGE_RECORD_SIZE} Bytes, from {self.path}")
                    ret.append(record)
                    total_size += len(record)
                    if total_size > cache_size:
                        chunk_current = start_index + i + 1
                        break
                    # TODO: zhaohanqing, same logic for next two
        elif self.proto_type == ZIP:
            with ExitStack() as stack:
                iters = [stack.enter_context(MbTablePartitionIterator(
                    mbtable_partition, start_index, max_iter)) for mbtable_partition in self.mbtable_partition_zip]
                for records in zip(*iters):
                    ret.append(records)
        elif self.is_twin_mbtable:
            with TwinMbTableListIterator(self.twin_mbtable, start_index, max_iter) as iter:
                for record in iter:
                    ret.append(record)
        else:
            with MbTableIterator(self.path, start_index, max_iter) as iter:
                for record in iter:
                    ret.append(record)
        remain_chunk = None
        if chunk_current is not None and chunk_current < chunk.stop:
            remain_chunk = Chunk(chunk.epoch, chunk.start,
                                 chunk.stop, chunk_current)
        
        # 检测 SDK 底层是否跳过了损坏的记录
        # 只在没有 cache_size 限制时检测（chunk_current is None 表示没有提前退出）
        if chunk_current is None and len(ret) < max_iter:
            skipped_count = max_iter - len(ret)
            logger.warning(
                f"[{format_path_for_logging(self.path)}] SDK 底层跳过了 {skipped_count} 条损坏记录: "
                f"chunk: epoch={chunk.epoch}, range=[{chunk.start}, {chunk.stop}), "
                f"expected={max_iter}, actual={len(ret)}"
            )
        
        return ret, remain_chunk

    def __iter__(self):
        # 空分区检测：如果当前 rank 分不到任何数据，立即标记为 exhausted
        if self._is_empty_partition:
            self.exhausted = True
            return
        
        self.init_epoch()
        prefetch_thread = threading.Thread(target=self.prefetch)
        prefetch_thread.daemon = True
        prefetch_thread.start()
        while True:
            try:
                chunk_data = self.cache.get()
                for data in chunk_data:
                    yield data
            except CacheNotFilled:
                time.sleep(0.1)
            except StopIteration:
                self.exhausted = True
                return

    def init_epoch(self):
        """
        初始化 epoch 迭代器，设置预取缓存。
        
        关键行为：
        1. max_epoch=None 时，epoch_iterator 是无限的 (0, 1, 2, ...)
           数据会无限循环，永不 exhausted
           
        2. max_epoch=N 时，epoch_iterator 是 range(current, N)
           数据循环 N 次后 exhausted
        
        3. chunks 是惰性迭代器（chain + generator）
           消耗完一个 epoch 的 chunk 后，自动产生下一个 epoch 的
           
        4. filterfalse 过滤已完成的 chunk（用于 checkpoint 恢复）
        
        各 rank 独立维护 epoch：
        - 各 rank 分到的数据量可能不同（小数据集时）
        - 分到数据少的 rank，epoch 推进更快
        - 这导致同一条数据在不同 rank 上被 yield 的次数不同
        
        示例（6 条数据，world_size=4，迭代 12 次）：
        - Rank 0: 分到 2 条 → 每条被 yield 6 次
        - Rank 2: 分到 1 条 → 这条被 yield 12 次（2倍！）
        """
        if self.max_epoch is not None and self.used.epoch >= self.max_epoch:
            self.exhausted = True
        self.cache = PrefetchCache(size=self.prefetch_chunk_cnt)
        # max_epoch=None 时无限循环，否则有限次
        epoch_iterator = itertools.count(start=self.used.epoch) if self.max_epoch is None else range(
            self.used.epoch, self.max_epoch)
        # 把所有 epoch 的 chunks 串起来（惰性求值）
        chunks = itertools.chain.from_iterable(
            (self.random_chunks(epoch) for epoch in epoch_iterator)
        )
        # 两层过滤逻辑：
        # 1. 同 epoch 内的 done chunks（正常完成的 chunk，下个 epoch 会重新读取）
        # 2. 跨 epoch 的空位置（_empty_positions，永久跳过）
        # 详见：docs/resume_empty_chunk_issue.md
        chunks = itertools.filterfalse(
            lambda chunk: (
                # 条件 1：同 epoch 内的 done chunk
                chunk in self.used.done.get(chunk.epoch, set())
                # 条件 2：跨 epoch 的空位置（永久跳过）
                or (chunk.start, chunk.stop) in self._empty_positions
            ),
            chunks
        )
        self.cache.submit(chunks)
        
        if self._empty_positions:
            logger.info(
                f"[{format_path_for_logging(self.path)}] init_epoch: 当前有 {len(self._empty_positions)} 个空 chunk 位置将被永久跳过"
            )

    def safe_chunk_size(self, chunk_size):
        """
        计算安全的 chunk_size，确保满足以下约束：
        
        1. chunk_size 必须是 2 的幂次（为了 checkpoint 兼容性）
        2. dataset_length >= total_workers（否则某些 worker 分到 0 条数据）
        3. num_chunks > total_workers（否则自动调小 chunk_size）
        
        为什么 chunk_size 必须是 2 的幂次？
        - 恢复 checkpoint 时，新旧 chunk_size 可能不同
        - 需要满足整除关系才能合并/拆分 chunk
        - 任意两个 2 的幂次必然满足整除关系（4|8, 8|16, etc.）
        
        自适应调整逻辑：
        - 如果 num_chunks <= total_workers，说明 chunk 太大
        - 缩小 chunk_size = _length // total_workers
        - 再向下取整为 2 的幂次：1 << (x.bit_length() - 1)
        
        空分区处理（allow_empty_partition=True 时）：
        - 当 _length < total_workers 时，不 raise，发出警告
        - 返回 chunk_size=1, num_chunks=_length
        - 某些 rank 分到 0 条数据，其迭代器立即 exhausted
        - 被从 weighted sampler 移除，不会死锁
        
        Args:
            chunk_size: 初始 chunk_size（必须是 2 的幂次）
            
        Returns:
            (chunk_size, num_chunks): 调整后的 chunk_size 和 chunk 总数
            
        Raises:
            AssertionError: chunk_size 不是 2 的幂次
            ValueError: 数据量小于 worker 总数（仅当 allow_empty_partition=False）
        """
        # 检查 chunk_size 是否为 2 的幂次（位运算技巧：2^n & (2^n - 1) == 0）
        assert chunk_size & (
            chunk_size - 1) == 0, f"chunk_size must be a power of 2, but got {chunk_size}"
        total_workers = self.num_workers * self.context.world_size
        if self._length < total_workers:
            if self.allow_empty_partition:
                # 允许空分区：返回最小配置
                # 某些 rank 分到 0 条数据，其迭代器立即 exhausted
                # 检查当前 rank 是否会分到数据
                # 使用跨步划分：rank 0 拿 row 0, rank 1 拿 row 1, ...
                # 如果 rank >= _length，则分不到数据
                if self.context.rank >= self._length:
                    self._is_empty_partition = True
                    self.exhausted = True  # 初始化时就标记为 exhausted，避免迭代时重复 warn
                    # 只在空 partition 的 rank 打印警告
                    dataset_name = self.path.split('/')[-1] if '/' in self.path else self.path
                    logger.warning(
                        f"【小数据集】Rank {self.context.rank} 分到空分区（数据集 '{dataset_name}' 仅 {self._length} 条，共 {total_workers} 个加载器）\n"
                        f"  已通过 allow_empty_partition=True 处理，不会死锁\n"
                        f"  ⚠️ 实际采样比例会偏低，建议: auto_adjust_weight_for_small_datasets=True 或离线工具 dataset_info_adjuster\n"
                        f"  文档: core/docs/small_dataset_weight_adjustment.md"
                    )
                # 返回 chunk_size=1（最小的 2 的幂次），num_chunks=数据量
                return 1, self._length
            else:
                # 默认行为：raise ValueError（向后兼容）
                # 提供详细的错误信息和解决方案
                error_msg = f"""
================================================================================
数据量不足错误（Small Dataset Error）
================================================================================

问题：数据集 '{self.path}' 的数据量 ({self._length}) < 并发加载器数量 ({total_workers})
      其中 total_workers = world_size ({self.context.world_size}) × num_workers ({self.num_workers})

原因：分布式训练使用跨步划分（Strided Splitting），每个 rank 只能看到部分数据。
      当数据量 < total_workers 时，某些 rank 分不到任何数据，无法正常训练。

================================================================================
解决方案
================================================================================

【方案 1】物理复制数据（简单但有限制）
  - 将数据集复制多份，使数据量 >= {total_workers}
  - ⚠️ 缺点：
    - 如果使用 row_range 划分 train/test，复制后验证集会泄漏到训练集
    - 需要手动更新 SSTable metadata
  - 适用于：不使用 row_range 的场景

【方案 2】允许空分区 + 权重调整（推荐）
  - 设置 allow_empty_partition=True 允许部分 rank 分到空数据
  - 空分区的 rank 会立即 exhausted，不会死锁
  - ⚠️ 需要调整权重，否则实际采样比例会偏离配置

  快速调整（在线近似，适用于小占比数据集）：
    construct_dataloader(
        ...,
        allow_empty_partition=True,
        auto_adjust_weight_for_small_datasets=True,  # 自动近似调整
    )

  精确调整（离线数值求解，推荐）：
    PYTHONPATH=. .venv/base/bin/python -m modelbest_audio_dataset.core.dataloader.dataset_info_adjuster \\
        --storage-yaml config/storage_setting.yaml \\
        --input config/dataset_info.yaml \\
        --output config/dataset_info_adjusted.yaml \\
        --world-size {self.context.world_size} \\
        --method exact

================================================================================
详细文档：modelbest_audio_dataset/core/docs/small_dataset_weight_adjustment.md
================================================================================
"""
                raise ValueError(error_msg)
        num_chunks = math.ceil(self._length / chunk_size)
        if num_chunks <= total_workers:
            # chunk 太大，需要缩小以确保每个 worker 都能分到数据
            chunk_size = self._length // total_workers
            # 向下取整为 2 的幂次：bit_length() 返回二进制位数
            # 示例：5 的 bit_length=3，1<<2=4；7 的 bit_length=3，1<<2=4
            chunk_size = 1 << (chunk_size.bit_length() - 1)
            num_chunks = math.ceil(self._length / chunk_size)
        return chunk_size, num_chunks

    def random_chunks(self, epoch):
        """
        生成当前 epoch 的 chunk 迭代器（按随机顺序）。
        
        数据划分机制（两级 strided splitting）：
        
        1. 第一级：按 world_size 划分（分布式 GPU）
           Range(0, 6, 1).subrange(rank=0, nsplits=4) → [0, 4]
           Range(0, 6, 1).subrange(rank=1, nsplits=4) → [1, 5]
           Range(0, 6, 1).subrange(rank=2, nsplits=4) → [2]
           Range(0, 6, 1).subrange(rank=3, nsplits=4) → [3]
        
        2. 第二级：按 num_workers 划分（DataLoader 多进程）
           进一步细分，每个 worker 只处理一部分 chunk
        
        跨步划分（strided）vs 连续划分：
        - 跨步划分：[0,2,4] 和 [1,3,5]（元素交错）
        - 连续划分：[0,1,2] 和 [3,4,5]（元素连续）
        - 跨步划分可以让各 rank 的数据分布更均匀
        
        小数据集的问题：
        - 当 dataset_length < world_size 时，部分 rank 分到 0 条数据
        - 这些 rank 的 random_chunks() 返回空迭代器
        - 其迭代器会立即 exhausted，被从 weighted sampler 移除
        - 不会死锁，但会导致数据分布不均衡
        
        Args:
            epoch: 当前 epoch 编号
            
        Returns:
            生成器，yield Chunk(epoch, start, stop) 对象
        """
        # 使用 chunk_seed（如果指定），否则使用 context.seed
        # 分离 chunk_seed 可以在 resume 时改变 chunk 顺序，同时保持 sampler state 有效
        seed = self.chunk_seed if self.chunk_seed is not None else self.context.seed
        if self.chunk_seed is not None and self.chunk_seed != self.context.seed:
            logger.info(
                f"[chunk_seed 覆盖] dataset={self.dataset_info.path}, "
                f"chunk_seed={self.chunk_seed} 覆盖了 context.seed={self.context.seed}. "
                f"这会改变该 rank 内 chunk 的迭代顺序，但不影响 chunk 的分区（哪些 chunk 属于哪个 rank）。"
            )
        random.seed(seed)
        world_size = self.context.world_size
        rank = self.context.rank
        num_workers, worker_id = get_worker_info()
        # we only iteratre through start ids as they uniquely mark each slice
        start_idx = self.dataset_info.row_range.start
        end_idx = self.dataset_info.row_range.end
        r = Range(start_idx, end_idx, self.chunk_size)
        # split index among multi-gpu workers (第一级划分)
        # Range.subrange 使用跨步划分：step *= nsplits, start += step * split
        r = r.subrange(split=rank, nsplits=world_size)
        # split index among multi-process dataloader workers (第二级划分)
        r = r.subrange(split=worker_id, nsplits=num_workers)
        # obtain random chunks (随机打乱顺序)
        chunks = (Chunk(epoch, st, min(st + self.chunk_size, end_idx))
                  for st in r.random_iterate())
        return chunks

    def prefetch(self):
        while True:
            try:
                chunk = self.cache.pull_task()
                chunk_data, remain_chunk = self.get_chunk_data(
                    chunk, self.cache_size)
                if remain_chunk is not None:
                    self.cache.push_task(remain_chunk)
                
                # 检测 None 数据（可能是 zlib 解压失败等 SDK 底层错误）
                unused_chunk_data = []
                active_set = self.used.active.get(chunk, set())
                for i, data in zip(range(chunk.current, chunk.stop), chunk_data):
                    if data is None:
                        # 打印详细信息，帮助定位损坏数据
                        logger.warning(
                            f"[{format_path_for_logging(self.path)}] 检测到损坏/空数据: "
                            f"chunk: epoch={chunk.epoch}, range=[{chunk.start}, {chunk.stop}), index={i}"
                        )
                        continue
                    if i in active_set:
                        continue
                    unused_chunk_data.append(
                        DetailedDoc(position=Position(chunk, i), raw=data, proto_type=self.proto_type,
                                    usage=self.usage, dataset_info=self.dataset_info)
                    )
                
                self.cache.put_result(unused_chunk_data)
            except CacheFull:
                time.sleep(0.1)
            except AllCached:
                break

    def checkpoint(self):
        return RangedDatasetCheckpoint(
            dataset_info=self.dataset_info,
            used=self.used,
            chunk_size=self.chunk_size,
            num_chunks=self.num_chunks,
        )

    def empty_checkpoint(self):
        return RangedDatasetCheckpoint(
            dataset_info=self.dataset_info,
            used=Used(),
            chunk_size=self.chunk_size,
            num_chunks=self.num_chunks,
        )

    def load_checkpoint(self, checkpoint: RangedDatasetCheckpoint):
        """
        从 checkpoint 恢复数据集状态（支持跨 chunk_size 配置恢复）。
        
        checkpoint 兼容性设计：
        - 保存和恢复时 chunk_size 可以不同
        - 要求：新旧 chunk_size 必须满足整除关系
        - 这就是为什么 chunk_size 必须是 2 的幂次！
        
        三种情况处理：
        
        1. chunk_size 相同：直接使用 checkpoint.used
        
        2. chunk_size 变大（合并小 chunk）：
           - 旧：chunk_size=4, chunks=[0-4), [4-8), [8-12), [12-16)
           - 新：chunk_size=8, chunks=[0-8), [8-16)
           - 需要把 [0-4)+[4-8) 合并为 [0-8)
           - 约束：new_chunk_size % old_chunk_size == 0
        
        3. chunk_size 变小（拆分大 chunk）：
           - 旧：chunk_size=8, chunks=[0-8), [8-16)
           - 新：chunk_size=4, chunks=[0-4), [4-8), [8-12), [12-16)
           - 需要把 [0-8) 拆分为 [0-4)+[4-8)
           - 约束：old_chunk_size % new_chunk_size == 0
        
        为什么 2 的幂次保证兼容？
        - 任意两个 2 的幂次必然满足整除关系
        - 4|8 ✓, 8|16 ✓, 4|16 ✓, 16|4 ✓
        - 如果允许非 2 的幂次（如 5, 7），则可能无法整除
        
        Args:
            checkpoint: RangedDatasetCheckpoint 对象
        """
        # 验证 checkpoint 的 chunk_size 也是 2 的幂次
        assert checkpoint.chunk_size & (
            checkpoint.chunk_size - 1) == 0, f"chunk_size must be a power of 2, but got {checkpoint.chunk_size}"

        # 情况 1：chunk_size 相同，直接使用
        if self.chunk_size == checkpoint.chunk_size:
            self.used = checkpoint.used

        # 情况 2：chunk_size 变大，需要合并小 chunk
        elif self.chunk_size > checkpoint.chunk_size:
            assert self.chunk_size % checkpoint.chunk_size == 0
            for epoch in checkpoint.used.done.keys():
                merge_chunk_map = defaultdict(set)
                for chunk in checkpoint.used.done[epoch]:
                    merge_start = chunk.start - chunk.start % checkpoint.chunk_size
                    merge_stop = min(len(self), merge_start +
                                     checkpoint.chunk_size)
                    merge_chunk_map[Chunk(epoch, merge_start, merge_stop)].add(
                        Chunk(epoch, chunk.start, chunk.stop))
                for merge_chunk, to_merge_chunks in merge_chunk_map.items():
                    if len(to_merge_chunks) == (merge_chunk.stop - merge_chunk.start) / checkpoint.chunk_size:
                        self.used.done.setdefault(
                            epoch, set()).add(merge_chunk)
                    else:
                        for to_merge_chunk in to_merge_chunks:
                            self.used.active.setdefault(merge_chunk, set()).update(
                                range(to_merge_chunk.start, to_merge_chunk.stop))
            for chunk, indexes in checkpoint.used.active.items():
                merge_start = chunk.start - chunk.start % self.chunk_size
                merge_stop = min(len(self), merge_start + self.chunk_size)
                self.used.active.setdefault(
                    Chunk(chunk.epoch, merge_start, merge_stop), set()).update(indexes)
        elif self.chunk_size < checkpoint.chunk_size:

            assert checkpoint.chunk_size % self.chunk_size == 0
            for epoch in checkpoint.used.done.keys():
                for chunk in checkpoint.used.done[epoch]:
                    for split_start in range(chunk.start, chunk.stop, self.chunk_size):
                        self.used.done.setdefault(epoch, set()).add(
                            Chunk(epoch, split_start, min(split_start + self.chunk_size, len(self))))
            for chunk, indexes in checkpoint.used.active.items():
                for split_start in range(chunk.start, chunk.stop, self.chunk_size):
                    split_stop = min(len(self), split_start + self.chunk_size)
                    split_indexes = set(
                        filter(lambda x: x >= split_start and x < split_stop, indexes))
                    if len(split_indexes) == split_stop - split_start:
                        self.used.done.setdefault(chunk.epoch, set()).add(
                            Chunk(chunk.epoch, split_start, split_stop))
                    else:
                        self.used.active.setdefault(
                            Chunk(chunk.epoch, split_start, split_stop), set()).update(split_indexes)

        if len(checkpoint.used.active) == 0 and len(checkpoint.used.done) == 0:
            self.used.epoch = 0
        else:
            epochs_not_exhausted = set()
            for chunk in checkpoint.used.active.keys():
                epochs_not_exhausted.add(chunk.epoch)
            epoch = 0
            for epoch in sorted(list(checkpoint.used.done.keys())):
                if len(checkpoint.used.done[epoch]) == checkpoint.num_chunks:
                    del checkpoint.used.done[epoch]
                else:
                    epochs_not_exhausted.add(epoch)
                    break
            epochs_not_exhausted.add(epoch + 1)
            self.used.epoch = min(epochs_not_exhausted, default=0)
        
        # 初始化 _empty_positions 和 _chunks_with_yield 为空
        # 注意：这些状态不持久化到 checkpoint
        # resume 后空 chunk 会在第一个 epoch 被检测并重新标记
        # 这个代价可接受（空 chunk 只会被多读一次）
        self._empty_positions = set()
        self._chunks_with_yield = set()

    def update(self, consumed_sample_indexes: Dict[Chunk, List[int]]):
        # chunk with lower epoch comes first
        for chunk, indexes in sorted(consumed_sample_indexes.items(), key=lambda x: x[0].epoch):
            assert chunk not in self.used.done, f"chunk {chunk} has been done in dataset {self.path} on rank {self.context.rank}, cannot update"
            self.used.active.setdefault(chunk, set()).update(set(indexes))

            if len(self.used.active[chunk]) == chunk.stop - chunk.start:
                self.used.done.setdefault(chunk.epoch, set()).add(chunk)
                del self.used.active[chunk]
                
                # NOTE: 空 chunk 检测已禁用。
                # mark_yield() 从未被外部调用，导致所有 chunk 被误判为空，
                # _empty_positions 错误膨胀，后续 epoch 数据全部被跳过。
                # 在 mark_yield 被正确集成之前，跳过此检测逻辑。
                self._chunks_with_yield.discard(chunk)

            for epoch in range(chunk.epoch - 1, -1, -1):
                cur_chunk = Chunk(epoch, chunk.start, chunk.stop)
                if cur_chunk in self.used.active:
                    # Note that, if data contains None, it will be filtered out in prefetch,
                    # active chunk with lower epoch may not len(chunk) == (chunk.stop - chunk.start), but it is still done
                    del self.used.active[cur_chunk]
                    self.used.done.setdefault(epoch, set()).add(cur_chunk)
                else:
                    break
    
    def mark_yield(self, chunk: Chunk) -> None:
        """
        标记一个 chunk 有产出
        
        这个方法应该由 RangedSegmentDataset 调用，当 segment yield 了数据时。
        用于跟踪哪些 chunk 有产出，以便在 chunk 完成时检测空 chunk。
        
        Args:
            chunk: 有产出的 chunk
        """
        self._chunks_with_yield.add(chunk)


if __name__ == '__main__':
    context = DatasetContext(world_size=1, rank=0, num_workers=1)
    dataset_info = RangedDatasetInfo(
        path="modelbest_audio_dataset/datasets/passage_level/scripts/small_set_for_dev/resources/sstable/v0.1-0331/asr_whisper_from_raw/voice.netdisk_part2_2024-09-26-1001-to-2000/part-00000",
        max_epoch=3,
        row_range=RowRange(start=1, end=13)
    )
    dataset = RangedPrefetchChunkDataset(
        context=context,
        dataset_info=dataset_info
    )
    print(
        f"len={len(dataset)}, chunk_size={dataset.chunk_size}, num_chunks={dataset.num_chunks}")
    i = 0
    for data in dataset:
        data: DetailedDoc
        print(data.position.index, data.position.chunk)
        consumed_sample_indexes = {
            data.position.chunk: set([data.position.index])}
        dataset.update(consumed_sample_indexes=consumed_sample_indexes)
        i += 1
        if i == 10:
            checkpoint = dataset.checkpoint()
            break

    print(checkpoint)
    dataset_next = RangedPrefetchChunkDataset(
        context=context,
        dataset_info=dataset_info,
    )
    dataset_next.load_checkpoint(checkpoint)
    for data in dataset_next:
        data: DetailedDoc
        print(data.position.index, data.position.chunk)
        consumed_sample_indexes = {
            data.position.chunk: set([data.position.index])}
        dataset_next.update(consumed_sample_indexes=consumed_sample_indexes)
        i += 1
        if i == 20:
            break
    checkpoint = dataset_next.checkpoint()
    print(checkpoint)

    dataset_next = RangedPrefetchChunkDataset(
        context=context,
        dataset_info=dataset_info,
    )
    dataset_next.load_checkpoint(checkpoint)
    for data in dataset_next:
        data: DetailedDoc
        print(data.position.index, data.position.chunk)
        consumed_sample_indexes = {
            data.position.chunk: set([data.position.index])}
        dataset_next.update(consumed_sample_indexes=consumed_sample_indexes)
