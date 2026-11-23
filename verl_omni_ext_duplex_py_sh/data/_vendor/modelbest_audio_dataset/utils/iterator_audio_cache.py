#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
迭代器专用的音频缓存管理器
只在 PassageLevelMultiTracksV2IteratorWithSDSimpleWindow 中使用
"""
from __future__ import annotations

from typing import Dict, Optional, Any, Tuple
from collections import OrderedDict
import weakref
import sys


class IteratorAudioCache:
    """
    迭代器专用的音频缓存
    
    特性：
    1. 实例级缓存（每个迭代器有自己的缓存）
    2. 自动内存管理
    3. LRU淘汰策略
    4. 缓存统计
    """
    
    def __init__(self, max_items: int = 100, max_memory_mb: float = 512):
        """
        初始化缓存
        
        Args:
            max_items: 最大缓存项数
            max_memory_mb: 最大内存使用（MB）
        """
        self.max_items = max_items
        self.max_memory_bytes = int(max_memory_mb * 1024 * 1024)
        
        # 使用OrderedDict实现LRU
        self._cache: OrderedDict[str, Any] = OrderedDict()
        self._size_map: Dict[str, int] = {}  # 记录每个缓存项的大小
        self._current_size = 0
        
        # 统计信息
        self.hits = 0
        self.misses = 0
        
    def _estimate_size(self, obj: Any) -> int:
        """估算对象大小"""
        try:
            # 对于bytes对象，直接返回长度
            if isinstance(obj, bytes):
                return len(obj)
            # 对于其他对象，使用sys.getsizeof
            return sys.getsizeof(obj)
        except:
            # 如果失败，返回一个默认值
            return 1024
    
    def _make_key(self, audio_id: str, start: float, end: float, 
                  track_type: str, window_idx: int) -> str:
        """生成缓存键"""
        # 使用简单的字符串拼接，避免复杂的哈希计算
        return f"{audio_id}:{track_type}:{window_idx}:{start:.3f}-{end:.3f}"
    
    def _evict_lru(self):
        """LRU淘汰策略"""
        while self._cache and (
            len(self._cache) >= self.max_items or 
            self._current_size > self.max_memory_bytes
        ):
            # 移除最老的项
            key, value = self._cache.popitem(last=False)
            if key in self._size_map:
                self._current_size -= self._size_map[key]
                del self._size_map[key]
    
    def get(self, audio_id: str, start: float, end: float,
            track_type: str, window_idx: int) -> Optional[Any]:
        """
        获取缓存的音频片段
        
        Returns:
            缓存的音频数据或None
        """
        key = self._make_key(audio_id, start, end, track_type, window_idx)
        
        if key in self._cache:
            # 移到末尾（最近使用）
            self._cache.move_to_end(key)
            self.hits += 1
            return self._cache[key]
        else:
            self.misses += 1
            return None
    
    def put(self, audio_id: str, start: float, end: float,
            track_type: str, window_idx: int, data: Any):
        """
        存储音频片段到缓存
        
        Args:
            audio_id: 音频标识
            start: 开始时间
            end: 结束时间
            track_type: 轨道类型
            window_idx: 窗口索引
            data: 要缓存的数据
        """
        key = self._make_key(audio_id, start, end, track_type, window_idx)
        size = self._estimate_size(data)
        
        # 如果单个项太大，不缓存
        if size > self.max_memory_bytes // 2:
            return
        
        # 如果已存在，先删除旧的
        if key in self._cache:
            if key in self._size_map:
                self._current_size -= self._size_map[key]
            del self._cache[key]
        
        # 检查是否需要淘汰
        self._evict_lru()
        
        # 添加新项
        self._cache[key] = data
        self._size_map[key] = size
        self._current_size += size
    
    def get_or_compute(self, audio_id: str, start: float, end: float,
                       track_type: str, window_idx: int,
                       compute_func, *args, **kwargs) -> Any:
        """
        获取缓存或计算
        
        Args:
            audio_id: 音频标识
            start: 开始时间
            end: 结束时间
            track_type: 轨道类型
            window_idx: 窗口索引
            compute_func: 计算函数
            *args, **kwargs: 传给计算函数的参数
            
        Returns:
            缓存的或新计算的结果
        """
        # 尝试从缓存获取
        result = self.get(audio_id, start, end, track_type, window_idx)
        if result is not None:
            return result
        
        # 计算新值
        result = compute_func(*args, **kwargs)
        
        # 存入缓存
        self.put(audio_id, start, end, track_type, window_idx, result)
        
        return result
    
    def clear(self):
        """清空缓存"""
        self._cache.clear()
        self._size_map.clear()
        self._current_size = 0
        self.hits = 0
        self.misses = 0
    
    def get_stats(self) -> Dict[str, Any]:
        """获取缓存统计"""
        total = self.hits + self.misses
        hit_rate = self.hits / total if total > 0 else 0
        
        return {
            'hits': self.hits,
            'misses': self.misses,
            'hit_rate': hit_rate,
            'items': len(self._cache),
            'memory_mb': self._current_size / (1024 * 1024),
            'max_memory_mb': self.max_memory_bytes / (1024 * 1024),
        }
    
    def __del__(self):
        """析构函数，确保释放内存"""
        self.clear()


class SliceAudioCached:
    """
    带缓存的音频切片函数包装器
    """
    
    def __init__(self, cache: IteratorAudioCache, audio_id: str):
        """
        初始化
        
        Args:
            cache: 缓存实例
            audio_id: 音频标识（用于缓存键）
        """
        self.cache = cache
        self.audio_id = audio_id
        
    def slice_audio(self, audio_bytes: bytes, start: float, end: float,
                   track_type: str = "unknown", window_idx: int = 0) -> bytes:
        """
        切片音频（带缓存）
        
        Args:
            audio_bytes: 音频数据
            start: 开始时间
            end: 结束时间
            track_type: 轨道类型
            window_idx: 窗口索引
            
        Returns:
            切片后的音频
        """
        from modelbest_audio_dataset.utils.audio import slice_audio_bytes
        
        return self.cache.get_or_compute(
            self.audio_id, start, end, track_type, window_idx,
            slice_audio_bytes, audio_bytes, start, end
        )
