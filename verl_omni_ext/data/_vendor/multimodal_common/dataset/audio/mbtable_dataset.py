from __future__ import annotations
from typing import List, Iterator
import torch.utils.data as torch_data

from modelbest_sdk.dataset.constant import *
from modelbest_sdk.file_format.mbtable_partition import MbTablePartition, MbTablePartitionIterator
from modelbest_sdk.dataset.thrift_wrapper.messages import Messages, AudioSnippet, Content, Audio, Msg, messages_thrift

from multimodal_common.dataset.audio.data_register import register_data_processor
from multimodal_common.dataset.parquetdataset import get_node_info
from multimodal_common.utils.logger import init_logger

logger = init_logger()


class SingleSourceMBTableMessagesDataset(torch_data.Dataset):
    def __init__(self, ds_name, data_dir: str, shuffle: bool = False, item_builder=None,
                processor='', intent='pretrain', llm_tokenizer=None, rank=None, world_size=None) -> None:
        """
        sstable dataset
        """
        super().__init__()
        '''
            # ds_name : "DatasetName_ProcessorType_PartitionType-shards_StartSplitIndex_EndSplitIndex_TotalSplitCount"
            # gigaspeech_ASR_train-shards_0_1_10
            # gigaspeech_ASR_train-shards_1_9_10
            # gigaspeech_ASR_train-shards_9_10_10
        '''
        self.ds_name = ds_name
        self.data_dir = data_dir
        self.shuffle = shuffle # 这里shuffle没用
        self.item_builder = item_builder
        if processor != '':
            self.processor = processor
        else:
            self.processor = register_data_processor[self.ds_name](llm_tokenizer=llm_tokenizer, dataset_name=self.ds_name)
        self.intent = intent
        self.mbtable = MbTablePartition(self.data_dir)

        if rank is None or world_size is None:
            rank, world_size = get_node_info()
        assert world_size > 0
   
        self.rank = rank
        self.world_size = world_size

        self.origin_len = self.mbtable.get_total_count()
        
        self.epoch = 0
        
        if "shards" in ds_name:
            self.start_split_index = int(self.ds_name.split('_')[-3])
            self.end_split_index = int(self.ds_name.split('_')[-2])
            self.total_split_count = int(self.ds_name.split('_')[-1])
            
            self.partition_start_index = (self.origin_len * self.start_split_index) // self.total_split_count
            self.partition_end_index = (self.origin_len * self.end_split_index) // self.total_split_count
            
            self.real_origin_len = self.partition_end_index - self.partition_start_index
            
            self.dataset_len = max(1, self.real_origin_len // self.world_size)
            logger.info(f"Rank {self.rank} of {self.world_size} has {self.dataset_len} samples in {self.ds_name} partition from {self.partition_start_index} to {self.partition_end_index} in total of {self.origin_len} samples")
        else:
            self.dataset_len = max(1, self.origin_len // self.world_size)
            self.real_origin_len = self.dataset_len
            self.partition_start_index = 0

            logger.info(f"Rank {self.rank} of {self.world_size} has {self.dataset_len} samples in {self.ds_name} in total of {self.origin_len} samples")

        return

    def __len__(self):
        return self.dataset_len

    def __getitem__(self, index, error_count=0):
        index = (self.world_size * index) + self.rank
        start_index = index + self.partition_start_index
        
        if index >= self.real_origin_len:
            raise IndexError("Index out of range within partition.")
        
        if start_index >= self.origin_len:
            start_index = start_index % self.origin_len
        
        if start_index == self.partition_start_index:
            logger.info(f"Rank {self.rank} of {self.world_size} has finished epoch {self.epoch} in {self.ds_name}")
            self.epoch += 1
            
        # print(f"Rank {self.rank} of {self.world_size} is reading line-{index} in {self.ds_name}")
        
        try:
            with MbTablePartitionIterator(self.mbtable, start_index=start_index, max_iterations=1) as iterator: # 我们只读一个
                for record in iterator:
                    data = Messages.deserialize(record)
                    break
            
            if self.processor:
                data = self.processor.process(data)
                
            if self.item_builder:
                data = self.item_builder.build_item(data, data_index=index)

            return data
        
        except Exception as e:
            print(f'Encountered error while reading line-{index}')
            import traceback
            traceback.print_exc()
            next_index = (index + 1) % self.dataset_len
            if error_count >= 1: # 1000次机会，不让训练崩掉
                raise e
            else:
                return self.__getitem__(next_index, error_count + 1)



class SingleSourceMBTableMessagesIterableDataset(torch_data.IterableDataset):
    def __init__(self, ds_name, data_dir: str, shuffle: bool = False, item_builder=None,
                processor='', intent='pretrain', llm_tokenizer=None, rank=None, world_size=None, start=None,total_max_length = 4096) -> None:
        """
        sstable dataset
        """
        super().__init__()
        '''
            # ds_name : "DatasetName_ProcessorType_PartitionType-shards_StartSplitIndex_EndSplitIndex_TotalSplitCount"
            # gigaspeech_ASR_train-shards_0_1_10
            # gigaspeech_ASR_train-shards_1_9_10
            # gigaspeech_ASR_train-shards_9_10_10
        '''
        self.ds_name = ds_name
        self.data_dir = data_dir
        self.shuffle = shuffle # 这里shuffle没用
        self.item_builder = item_builder
        if processor != '':
            self.processor = processor
        else:
            self.processor = register_data_processor[self.ds_name](llm_tokenizer=llm_tokenizer, dataset_name=self.ds_name, llm_max_token=total_max_length)
        self.intent = intent
        try:
            self.mbtable = MbTablePartition(self.data_dir)
        except Exception as e:
            print(f'Encountered error while reading {self.data_dir}')
            import traceback
            traceback.print_exc()
            raise e

        if rank is None or world_size is None:
            rank, world_size = get_node_info()
        assert world_size > 0
   
        self.rank = rank
        self.world_size = world_size

        self.origin_len = self.mbtable.get_total_count()

        self.reset_iterator = False
        
        self.epoch = 0
        
        if "shards" in ds_name:
            self.start_split_index = int(self.ds_name.split('_')[-3])
            self.end_split_index = int(self.ds_name.split('_')[-2])
            self.total_split_count = int(self.ds_name.split('_')[-1])
            
            self.partition_start_index = (self.origin_len * self.start_split_index) // self.total_split_count
            self.partition_end_index = (self.origin_len * self.end_split_index) // self.total_split_count
            
            self.real_origin_len = self.partition_end_index - self.partition_start_index
            
            self.dataset_len = max(1, self.real_origin_len // self.world_size)

            self.start = min(self.partition_start_index + self.dataset_len * self.rank, self.partition_end_index)
            self.end = min(self.partition_start_index + self.dataset_len * (self.rank + 1), self.partition_end_index)

            # 零头放在最后一个 rank
            if self.real_origin_len > self.world_size and self.rank == self.world_size-1:
                self.dataset_len += (self.real_origin_len % self.world_size)
                self.end += (self.real_origin_len % world_size)
                self.end = min(self.end, self.origin_len)


            logger.info(f"shards: Rank {self.rank} of {self.world_size} has {self.dataset_len} samples in {self.ds_name} partition from {self.start} to {self.end} in total of {self.origin_len} samples")
        else:
            self.dataset_len = max(1, self.origin_len // self.world_size)
            self.real_origin_len = self.dataset_len
            self.partition_start_index = 0

            self.start = min(self.dataset_len * self.rank, self.origin_len)
            self.end = min(self.dataset_len * (self.rank + 1), self.origin_len)

            # 零头放在最后一个 rank
            if self.real_origin_len > self.world_size and self.rank == self.world_size-1:
                self.dataset_len += (self.real_origin_len % self.world_size)
                self.end += (self.real_origin_len % world_size)
                self.end = min(self.end, self.origin_len)


            logger.info(f"Rank {self.rank} of {self.world_size} has {self.dataset_len} samples in {self.ds_name} partition from {self.start} to {self.end} in total of {self.origin_len} samples")

        if start and start+1 >= self.start and start+1 < self.end:
            self.resume_start = start+1
            logger.info(f"Rank {self.rank} of {self.world_size} resume {self.ds_name} from start_index={self.resume_start}")     
        else:
            self.resume_start = self.start

        return
    
    def __len__(self):
        return self.dataset_len
    
    def __iter__(self):
        index = self.resume_start
        max_iterations = self.end - self.resume_start
        
        if self.resume_start >= self.origin_len:
            yield None

        self.mb_iterator = MbTablePartitionIterator(self.mbtable, start_index=self.resume_start, max_iterations=max_iterations)
        with self.mb_iterator as iterator:
            logger.info(f"Rank {self.rank} of {self.world_size} start epoch {self.epoch} in {self.ds_name}, start_index={self.resume_start}")
            
            for record in iterator:
                try:
                    data = Messages.deserialize(record)

                    if self.processor:
                        data = self.processor.process(data)

                    if self.item_builder:
                        data = self.item_builder.build_item(data)

                    yield (f'{self.ds_name}###{self.epoch}###{index}', data)
                    index += 1
                
                except Exception as e:
                    import traceback
                    traceback.print_exc()
                    index += 1
                    continue

                if self.reset_iterator:
                    logger.info(f"*************Rank {self.rank} of {self.world_size} reset iterator in {self.ds_name}*************")
                    current_file_index, current_pos = self.mbtable.get_file_index_and_position(self.resume_start)
                    self.mb_iterator.iterator.__exit__(None, None, None)
                    self.mb_iterator.iterator = None
                    self.mb_iterator.iterations_count = 0
                    self.mb_iterator.current_file_index = current_file_index
                    self.mb_iterator.current_pos = current_pos
                    self.reset_iterator = False

            self.epoch += 1
            self.resume_start = self.start
            logger.info(f"Rank {self.rank} of {self.world_size} has finished epoch {self.epoch} in {self.ds_name}")


class MultiDataSourceDataset(torch_data.Dataset):
    def __init__(self, data_sources: List[SingleSourceMBTableMessagesDataset], data_source_weights: List[int], shuffle=False):
        super().__init__()

        self.ds_list = data_sources

        self.sum_weight = sum(data_source_weights)
        self.ds_weights = data_source_weights
        for weight in self.ds_weights:
            assert isinstance(weight, int), 'weight must be integer'

        self.offset2ds = {}
        self.offset2wt = {}
        self.offset2pd = {}
        self.prepare_offset2ds()

        ds_loops = []
        for ds, wt in zip(self.ds_list, self.ds_weights):
            ds_loop = len(ds) // wt
            ds_loops.append(ds_loop)
        max_loop = max(ds_loops)
        self.size = max_loop * self.sum_weight
        
        if shuffle:
            for ds in self.ds_list:
                assert ds.shuffle, f'Single dataset {ds} not shuffled, but multi-source dataset required to be shuffled'

    def prepare_offset2ds(self):
        offset = 0
        for ds, weight in zip(self.ds_list, self.ds_weights):
            pd = offset
            for _ in range(weight):
                self.offset2ds[offset] = ds
                self.offset2wt[offset] = weight
                self.offset2pd[offset] = pd
                offset += 1

    def __getitem__(self, index):
        n_loop = index // self.sum_weight
        offset = index % self.sum_weight

        ds = self.offset2ds[offset]
        ds_inner_idx = n_loop * \
            self.offset2wt[offset] + offset - self.offset2pd[offset]
        ds_inner_idx = ds_inner_idx % len(ds)

        return ds[ds_inner_idx]

    def __len__(self):
        return self.size

def create_multi_data_source_dataset(
    data_source_names, 
    data_source_paths, 
    data_source_weights, 
    data_processors, 
    shuffle=False, 
    item_builder=None, 
):
    ds_list = []
    for name, path, processor in zip(data_source_names, data_source_paths, data_processors):
        ds = SingleSourceMBTableMessagesDataset(
            name, 
            path, 
            processor=processor, 
            shuffle=shuffle, 
            item_builder=item_builder
        )
        ds_list.append(ds)
    return MultiDataSourceDataset(ds_list, data_source_weights)

class DistributedMultiSourceIterableDataset(torch_data.IterableDataset):
    def __init__(
        self, 
        mapping_dataset, 
        random_sampler, 
        estimated_len_dataset,
        item_builder=None,
    ) -> None:
        super().__init__()
        self.dataset = mapping_dataset
        self.random_sampler = random_sampler
        self.item_builder = item_builder
        self.len = estimated_len_dataset
    
    def __len__(self):
        return self.len
    
    def __iter__(self):
        for raw_data_idx in self.random_sampler:
            try:
                raw_data = self.dataset[raw_data_idx]
                
            except:
                import traceback
                print(f'Encountered error while reading raw line-{raw_data_idx}')
                traceback.print_exc()
                continue
            
            try:
                yield from self.item_builder.build_item(raw_data, data_index=raw_data_idx)
            
            except:
                import traceback
                print(f'Encountered error while building raw line-{raw_data_idx}')
                traceback.print_exc()
        
        return
    
    
class DistributedIterableDataset(torch_data.IterableDataset):
    def __init__(
        self, 
        mapping_dataset, 
        random_sampler, 
        estimated_len_dataset=100_0000,
        item_builder=None,
    ) -> None:
        super().__init__()
        self.dataset = mapping_dataset
        self.random_sampler = random_sampler
        self.item_builder = item_builder
        self.len = estimated_len_dataset
    
    def __len__(self):
        return self.len
    
    def __iter__(self):
        for raw_data_idx in self.random_sampler:
            try:
                raw_data_generator = self.dataset[raw_data_idx]
            except Exception as e:
                print("fuck:", e)
                import traceback
                print(f'Encountered error while reading raw line-{raw_data_idx}')
                traceback.print_exc()
                continue
            
            if isinstance(raw_data_generator, Iterator):
                try:
                    for item in raw_data_generator:
                        data = self.item_builder.build_item(item)
                        yield data
                except Exception as e:
                    import traceback
                    print(f'Encountered error while processing & building #{raw_data_idx}')
                    traceback.print_exc()

            else: 
                try:
                    item = raw_data_generator
                    data = self.item_builder.build_item(item)
                    yield data
                except Exception as e:
                    import traceback
                    print(f'Encountered error while building #{raw_data_idx}')
                    traceback.print_exc()
                continue
        return
