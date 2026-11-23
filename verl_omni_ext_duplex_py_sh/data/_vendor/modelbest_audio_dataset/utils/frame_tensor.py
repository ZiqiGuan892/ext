"""
视频帧张量容器模块

提供用于管理视频帧序列及其时间戳的 FrameTensor 类。
支持多种格式（PIL Image、base64 字符串、torch tensor、numpy array）的输入输出。
"""
from __future__ import annotations

import io
import base64
from dataclasses import dataclass, field
from typing import Optional, Tuple, Union, List, Sequence, Dict, Any
import numpy as np
from PIL import Image

try:
    import torch
    _HAS_TORCH = True
except Exception:
    _HAS_TORCH = False

try:
    import cv2
    _HAS_CV2 = True
except Exception:
    _HAS_CV2 = False


def _assert(cond: bool, msg: str):
    if not cond:
        raise ValueError(msg)


def _fps_to_frame_duration(fps: float) -> float:
    """将帧率转换为每帧持续时间（秒）"""
    return 1.0 / fps if fps > 0 else 0.0


@dataclass
class FrameData:
    """单帧数据容器"""
    frame: Union[np.ndarray, "torch.Tensor"]  # (C, H, W) 或 (H, W, C)
    real_timestamp: float  # 原始视频中的时间戳（秒）
    new_timestamp: Optional[float] = None  # 重新采样后的时间戳（秒）
    metadata: Dict[str, Any] = field(default_factory=dict)  # 额外元数据

    def to_tensor(self, device=None, dtype=None) -> "torch.Tensor":
        """转换为 PyTorch tensor"""
        _assert(_HAS_TORCH, "需要安装 PyTorch")
        
        if isinstance(self.frame, torch.Tensor):
            tensor = self.frame
        else:
            # numpy array -> tensor
            tensor = torch.from_numpy(self.frame)
        
        if dtype is not None:
            tensor = tensor.to(dtype)
        if device is not None:
            tensor = tensor.to(device)
        
        return tensor
    
    def to_numpy(self) -> np.ndarray:
        """转换为 numpy array"""
        if isinstance(self.frame, np.ndarray):
            return self.frame
        elif _HAS_TORCH and isinstance(self.frame, torch.Tensor):
            return self.frame.cpu().numpy()
        else:
            raise TypeError(f"Unsupported frame type: {type(self.frame)}")
    
    def to_pil(self, mode: str = "RGB") -> Image.Image:
        """转换为 PIL Image"""
        arr = self.to_numpy()
        
        # 处理不同的形状格式
        if arr.ndim == 3:
            if arr.shape[0] in [1, 3, 4]:  # (C, H, W)
                arr = np.transpose(arr, (1, 2, 0))
            # 现在是 (H, W, C)
            
            # 处理值域
            if arr.dtype == np.float32 or arr.dtype == np.float64:
                if arr.max() <= 1.0:
                    arr = (arr * 255).astype(np.uint8)
                else:
                    arr = arr.astype(np.uint8)
            
            if arr.shape[2] == 1:
                arr = arr.squeeze(2)  # (H, W)
        
        return Image.fromarray(arr).convert(mode)


@dataclass
class FrameTensor:
    """视频帧序列容器，管理多个帧及其时间戳"""
    
    frames: List[FrameData]
    fps: float  # 帧率
    original_fps: Optional[float] = None  # 原始帧率（如果重采样过）
    
    def __post_init__(self):
        # 允许空的 frames 列表（用于表示空视频或错误情况）
        _assert(self.fps > 0, "fps 必须为正数")
        
        if self.original_fps is None:
            self.original_fps = self.fps
            
    @classmethod
    def from_dict_list(
        cls,
        dict_list: List[Dict[str, Any]],
        fps: float = 1.0,
        original_fps: Optional[float] = None,
    ) -> "FrameTensor":
        """从字典列表创建（如 opencv_extract_frames_fps 返回的 res_list）"""
        frame_data_list = []
        
        for item in dict_list:
            frame = item['frame']
            real_ts = item.get('real_timestamps', 0.0)
            new_ts = item.get('new_timestamps', real_ts)
            
            # 处理 frame 数据
            if isinstance(frame, str):
                # base64
                decoded_bytes = base64.b64decode(frame)
                img = Image.open(io.BytesIO(decoded_bytes))
                arr = np.array(img)
                if arr.ndim == 2:
                    arr = arr[:, :, None]
                arr = np.transpose(arr, (2, 0, 1))
                frame_tensor = arr.astype(np.float32) / 255.0
                
            elif isinstance(frame, Image.Image):
                # PIL Image
                arr = np.array(frame)
                if arr.ndim == 2:
                    arr = arr[:, :, None]
                arr = np.transpose(arr, (2, 0, 1))
                frame_tensor = arr.astype(np.float32) / 255.0
                
            elif isinstance(frame, np.ndarray):
                frame_tensor = frame
                
            elif _HAS_TORCH and isinstance(frame, torch.Tensor):
                frame_tensor = frame
                
            else:
                raise TypeError(f"不支持的帧类型: {type(frame)}")
            
            frame_data = FrameData(
                frame=frame_tensor,
                real_timestamp=real_ts,
                new_timestamp=new_ts,
                metadata=item.get('metadata', {})
            )
            frame_data_list.append(frame_data)
        
        return cls(frames=frame_data_list, fps=fps, original_fps=original_fps)
    
    @property
    def num_frames(self) -> int:
        """帧数"""
        return len(self.frames)
    
    @property
    def duration(self) -> float:
        """视频时长（秒）"""
        if self.num_frames == 0:
            return 0.0
        # 使用 new_timestamp 计算时长
        return max(f.new_timestamp or f.real_timestamp for f in self.frames)
    
    @property
    def shape(self) -> Tuple[int, ...]:
        """返回第一帧的形状（假设所有帧形状相同）"""
        if self.num_frames == 0:
            return (0, 0, 0)
        first = self.frames[0].to_numpy()
        return first.shape
    
    def get_frame(self, index: int) -> FrameData:
        """获取指定索引的帧"""
        _assert(0 <= index < self.num_frames, f"索引 {index} 超出范围 [0, {self.num_frames})")
        return self.frames[index]
    
    def get_frame_at_time(self, timestamp: float) -> Optional[FrameData]:
        """获取指定时间戳最近的帧"""
        if self.num_frames == 0:
            return None
        
        # 找最接近的帧
        best_frame = None
        min_diff = float('inf')
        
        for frame in self.frames:
            ts = frame.new_timestamp if frame.new_timestamp is not None else frame.real_timestamp
            diff = abs(ts - timestamp)
            if diff < min_diff:
                min_diff = diff
                best_frame = frame
        
        return best_frame
    
    def slice_time(
        self,
        start: float,
        end: float,
        copy: bool = False
    ) -> "FrameTensor":
        """按时间切片"""
        selected_frames = []
        
        for frame in self.frames:
            ts = frame.new_timestamp if frame.new_timestamp is not None else frame.real_timestamp
            if start <= ts <= end:
                if copy:
                    # 深拷贝
                    new_frame_data = FrameData(
                        frame=frame.to_numpy().copy(),
                        real_timestamp=frame.real_timestamp,
                        new_timestamp=frame.new_timestamp,
                        metadata=frame.metadata.copy()
                    )
                    selected_frames.append(new_frame_data)
                else:
                    selected_frames.append(frame)
        
        if len(selected_frames) == 0:
            # 返回空的 FrameTensor
            return FrameTensor(frames=[], fps=self.fps, original_fps=self.original_fps)
        
        return FrameTensor(
            frames=selected_frames,
            fps=self.fps,
            original_fps=self.original_fps
        )
    
    def slice_index(
        self,
        start: int,
        end: int,
        copy: bool = False
    ) -> "FrameTensor":
        """按索引切片"""
        start = max(0, min(start, self.num_frames))
        end = max(0, min(end, self.num_frames))
        
        if copy:
            selected_frames = []
            for i in range(start, end):
                frame = self.frames[i]
                new_frame = FrameData(
                    frame=frame.to_numpy().copy(),
                    real_timestamp=frame.real_timestamp,
                    new_timestamp=frame.new_timestamp,
                    metadata=frame.metadata.copy()
                )
                selected_frames.append(new_frame)
        else:
            selected_frames = self.frames[start:end]
        
        return FrameTensor(
            frames=selected_frames,
            fps=self.fps,
            original_fps=self.original_fps
        )
    
    def to_tensor_batch(
        self,
        device=None,
        dtype=None
    ) -> "torch.Tensor":
        """
        将所有帧转换为一个批量 tensor
        返回形状: (N, C, H, W) 其中 N 是帧数
        """
        _assert(_HAS_TORCH, "需要安装 PyTorch")
        _assert(self.num_frames > 0, "没有帧可以转换")
        
        tensors = []
        for frame_data in self.frames:
            t = frame_data.to_tensor(device=device, dtype=dtype)
            # 确保是 (C, H, W) 格式
            if t.ndim == 2:  # (H, W)
                t = t.unsqueeze(0)  # (1, H, W)
            elif t.ndim == 3 and t.shape[2] in [1, 3, 4]:  # (H, W, C)
                t = t.permute(2, 0, 1)  # (C, H, W)
            tensors.append(t)
        
        return torch.stack(tensors, dim=0)
    
    def to_numpy_batch(self) -> np.ndarray:
        """
        将所有帧转换为一个批量 numpy array
        返回形状: (N, C, H, W) 其中 N 是帧数
        """
        _assert(self.num_frames > 0, "没有帧可以转换")
        
        arrays = []
        for frame_data in self.frames:
            arr = frame_data.to_numpy()
            # 确保是 (C, H, W) 格式
            if arr.ndim == 2:  # (H, W)
                arr = arr[None, :, :]  # (1, H, W)
            elif arr.ndim == 3 and arr.shape[2] in [1, 3, 4]:  # (H, W, C)
                arr = np.transpose(arr, (2, 0, 1))  # (C, H, W)
            arrays.append(arr)
        
        return np.stack(arrays, axis=0)
    
    def to_pil_list(self, mode: str = "RGB") -> List[Image.Image]:
        """将所有帧转换为 PIL Image 列表"""
        return [frame_data.to_pil(mode=mode) for frame_data in self.frames]
    
    def concat(self, *others: "FrameTensor") -> "FrameTensor":
        """拼接多个 FrameTensor"""
        all_frames = list(self.frames)
        
        for other in others:
            _assert(other.fps == self.fps, f"帧率不匹配: {other.fps} != {self.fps}")
            all_frames.extend(other.frames)
        
        return FrameTensor(
            frames=all_frames,
            fps=self.fps,
            original_fps=self.original_fps
        )
    
    def save_frames(
        self,
        output_dir: str,
        prefix: str = "frame",
        format: str = "jpg",
        quality: int = 95
    ) -> List[str]:
        """将所有帧保存为图像文件"""
        import os
        os.makedirs(output_dir, exist_ok=True)
        
        saved_paths = []
        for i, frame_data in enumerate(self.frames):
            img = frame_data.to_pil()
            
            # 生成文件名，包含时间戳信息
            ts = frame_data.new_timestamp or frame_data.real_timestamp
            filename = f"{prefix}_{i:04d}_t{ts:.3f}.{format}"
            filepath = os.path.join(output_dir, filename)
            
            if format.lower() in ['jpg', 'jpeg']:
                img.save(filepath, quality=quality)
            else:
                img.save(filepath)
            
            saved_paths.append(filepath)
        
        return saved_paths
    
    def get_timestamps(self, use_new: bool = True) -> List[float]:
        """获取所有帧的时间戳列表"""
        if use_new:
            return [f.new_timestamp if f.new_timestamp is not None else f.real_timestamp 
                    for f in self.frames]
        else:
            return [f.real_timestamp for f in self.frames]
    
    def resample(self, target_fps: float) -> "FrameTensor":
        """重采样到目标帧率（简单的最近邻采样）"""
        if target_fps == self.fps:
            return self
        
        duration = self.duration
        target_frame_count = int(duration * target_fps)
        
        if target_frame_count == 0:
            return FrameTensor(frames=[], fps=target_fps, original_fps=self.original_fps)
        
        new_frames = []
        for i in range(target_frame_count):
            target_time = i / target_fps
            frame = self.get_frame_at_time(target_time)
            if frame is not None:
                # 创建新的 FrameData，更新 new_timestamp
                new_frame = FrameData(
                    frame=frame.frame,  # 共享数据，不复制
                    real_timestamp=frame.real_timestamp,
                    new_timestamp=target_time,
                    metadata=frame.metadata
                )
                new_frames.append(new_frame)
        
        return FrameTensor(
            frames=new_frames,
            fps=target_fps,
            original_fps=self.original_fps
        )
    
    def __len__(self) -> int:
        return self.num_frames
    
    def __getitem__(self, index: Union[int, slice]) -> Union[FrameData, "FrameTensor"]:
        if isinstance(index, int):
            return self.get_frame(index)
        elif isinstance(index, slice):
            return self.slice_index(
                index.start or 0,
                index.stop or self.num_frames,
                copy=False
            )
        else:
            raise TypeError(f"不支持的索引类型: {type(index)}")
    
    def __repr__(self) -> str:
        return (f"FrameTensor(num_frames={self.num_frames}, "
                f"fps={self.fps}, duration={self.duration:.2f}s, "
                f"shape={self.shape})")


# 便捷函数
def concat_frame_tensors(tensors: Sequence[FrameTensor]) -> FrameTensor:
    """拼接多个 FrameTensor"""
    _assert(len(tensors) > 0, "输入列表不能为空")
    base = tensors[0]
    return base.concat(*tensors[1:])


def create_empty_frame_tensor(fps: float = 30.0) -> FrameTensor:
    """创建空的 FrameTensor"""
    return FrameTensor(frames=[], fps=fps)
