"""
视频抽帧和音频抽取工具模块

提供从视频文件中抽取视频帧和音频的功能：
1. opencv_extract_frames_fps: 使用OpenCV抽取视频帧
2. torchcodec_extract_frames_fps: 使用TorchCodec抽取视频帧（支持GPU加速）
3. ffmpeg_extract_frames_fps: 使用FFmpeg抽取视频帧（管道模式）
4. ffmpeg_segment_extract_frames_fps: 使用FFmpeg Segment抽取视频帧（性能最优）
5. extract_audio_from_video: 从视频中抽取音频，输出单声道16kHz WAV格式

通过环境变量 MB_VIDEO_EXTRACT_METHOD 可以选择具体实现:
- opencv: OpenCV实现（兼容性好）
- torchcodec: TorchCodec实现（支持GPU加速）
- ffmpeg: FFmpeg管道模式（平衡性能）
- ffmpeg_segment: FFmpeg Segment模式（性能最优，默认）
"""
from __future__ import annotations

import cv2
import io
import base64
from PIL import Image
import tempfile
import os
import random
import gc
import weakref
import warnings
import numpy as np
from typing import List, Tuple
from pathlib import Path
from typing import Union
import librosa
import soundfile as sf
import torch
import logging
import time
import json
import subprocess
logger = logging.getLogger(__name__)
# 简单调试开关
DEBUG_ENABLED = os.environ.get('MB_VIDEO_DEBUG') is not None
if DEBUG_ENABLED:
    logging.basicConfig(level=logging.DEBUG)

# ========================================================================================
# 全局输出格式控制 - 如果设置了，会覆盖所有函数的输出参数
# ========================================================================================
# 可选值: to_base64, to_pilimg, to_tensor, 或者不设置（使用函数参数）
GLOBAL_OUTPUT_FORMAT = os.environ.get('MB_VIDEO_OUTPUT_FORMAT', '').lower()
logger.info(f"Set GLOBAL_OUTPUT_FORMAT: {GLOBAL_OUTPUT_FORMAT}")
def _apply_global_output_format(to_base64=False, to_pilimg=True, to_tensor=False):
    """
    应用全局输出格式设置，如果有的话会覆盖函数参数
    
    返回: (to_base64, to_pilimg, to_tensor) 的元组
    """
    if GLOBAL_OUTPUT_FORMAT == 'to_base64':
        return (True, False, False)
    elif GLOBAL_OUTPUT_FORMAT == 'to_pilimg':
        return (False, True, False)
    elif GLOBAL_OUTPUT_FORMAT == 'to_tensor':
        return (False, False, True)
    else:
        # 没有全局设置，使用原始参数
        return (to_base64, to_pilimg, to_tensor)

# 尝试导入 FrameTensor（可选）
try:
    from modelbest_audio_dataset.utils.frame_tensor import FrameTensor, FrameData
    _HAS_FRAME_TENSOR = True
except Exception:
    _HAS_FRAME_TENSOR = False

def time_to_seconds(time_str):
    """将时间字符串（如 '00:01:10.000'）转换为秒数"""
    hours, minutes, seconds = map(float, time_str.split(":"))
    return hours * 3600 + minutes * 60 + seconds

def floor_to_chunk(value, chunk):
    """将值向下取整到最接近的 chunk 的倍数"""
    return (value // chunk) * chunk

def ceil_to_chunk(value, chunk):
    """将值向上取整到最接近的 chunk 的倍数"""
    # 如果chunk是小于1的浮点数
    if chunk < 1:
        value = round(value * 900)
        chunk = round(chunk * 900)
        value = ((value + chunk - 1) // chunk) * chunk
        value = value / 900
    else:
        value = ((value + chunk - 1) // chunk) * chunk
    return value

def convert_timestamps_to_seconds(data, audio_chunk):
    """
    将时间戳转换为秒数，并确保所有时间戳可以被 audio_chunk 整除。
    
    参数：
    - data: 包含描述和时间戳的列表。
    - audio_chunk: 时间戳需要被整除的音频块大小（如 1 秒）。
    
    返回：
    - 转换后的时间戳数据。
    """

    for item in data:
        timestamp = item["timestamp"]
        
        start_seconds = time_to_seconds(timestamp["start_timestamp"])
        end_seconds = time_to_seconds(timestamp["end_timestamp"])
        if start_seconds == end_seconds:
            end_seconds = start_seconds + audio_chunk

        start_seconds = floor_to_chunk(start_seconds, audio_chunk)
        end_seconds = ceil_to_chunk(end_seconds, audio_chunk)
        
        if (end_seconds - start_seconds) < audio_chunk:
            # 如果时间段小于 audio_chunk，则将结束时间戳设置为开始时间戳加上 audio_chunk
            end_seconds = start_seconds + audio_chunk

        timestamp["start_timestamp"] = start_seconds
        timestamp["end_timestamp"] = end_seconds

    return data

def blur_bottom_percentage(frame, percentage=0.15, blur_strength=21):
    """
    Apply blur to the bottom percentage of the frame
    Args:
        frame: numpy array image (BGR format)
        percentage: percentage of height to blur from bottom (0.0 to 1.0)
        blur_strength: blur kernel size (should be odd number, larger = more blur)
    Returns:
        frame with blurred bottom region
    """
    if frame is None or frame.size == 0:
        return frame
    
    # Make a copy to avoid modifying the original
    blurred_frame = frame.copy()
    
    height, width = frame.shape[:2]
    blur_height = int(height * percentage)
    
    if blur_height <= 0:
        return blurred_frame
    
    # Ensure blur_strength is odd and at least 3
    if blur_strength % 2 == 0:
        blur_strength += 1
    blur_strength = max(3, blur_strength)
    
    # Extract the bottom region
    bottom_region = blurred_frame[-blur_height:, :]
    
    # Apply Gaussian blur to the bottom region
    blurred_bottom = cv2.GaussianBlur(bottom_region, (blur_strength, blur_strength), 0)
    
    # Replace the bottom region with the blurred version
    blurred_frame[-blur_height:, :] = blurred_bottom
    
    return blurred_frame

def uniform_sample(l, n):
    gap = len(l) / n
    idxs = [int(i * gap + gap / 2) for i in range(n)]
    idxs = sorted(set(idxs))
    return [l[i] for i in idxs], idxs


def opencv_extract_frames_fps(vpath=None,
                              mp4_bytes=None,
                              num_frames=None,
                              fps=1.0,
                              start_sec=None,
                              end_sec=None,
                              to_base64=False,
                              to_pilimg=True,
                              to_tensor=False,
                              to_frame_tensor=False,
                              tmp_dir='/user/tmp',
                              apply_blur=False):
    """ Evenly sampling 'num_frames' frames according to given fps if 'num_frames' is given,
          elsewise sampling all frames according to 'fps'.
    """
    # 应用全局输出格式设置（如果有的话）
    to_base64, to_pilimg, to_tensor = _apply_global_output_format(to_base64, to_pilimg, to_tensor)
    
    if DEBUG_ENABLED:
        start_time = time.time()
        
    if vpath is not None and mp4_bytes is not None:
        raise ValueError("只能指定 vpath 或 mp4_bytes 中的一个，不能同时指定两者。")
    if vpath is None and mp4_bytes is None:
        raise ValueError("必须指定 vpath 或 mp4_bytes 中的一个。")

    tmp_file_path = None  # 初始化临时文件路径

    try:
        # 处理字节数据的情况
        if mp4_bytes is not None:
            with tempfile.NamedTemporaryFile(suffix=".mp4", delete=False, dir=tmp_dir) as tmp_file:
                tmp_file.write(mp4_bytes)
                tmp_file_path = tmp_file.name
            video_path_to_check = tmp_file_path
        else:
            video_path_to_check = vpath
        
        # 直接尝试打开视频，如果失败就退出
        fcap = cv2.VideoCapture(video_path_to_check)

        if not fcap.isOpened():
            fcap.release()
            logger.error(f"无法打开视频流，请检查输入的路径或字节数据是否有效. input: {vpath} or mp4_bytes")
            if to_frame_tensor and _HAS_FRAME_TENSOR:
                return FrameTensor(frames=[], fps=fps)
            return [], [], [], []

        FPS = fcap.get(cv2.CAP_PROP_FPS)
        FCOUNT = fcap.get(cv2.CAP_PROP_FRAME_COUNT)

        # 检查基本参数，异常就直接退出
        if FPS <= 0 or FCOUNT <= 0:
            logger.warning(f"视频参数异常: FPS={FPS}, FCOUNT={FCOUNT}, input: {vpath} or mp4_bytes")
            fcap.release()
            if to_frame_tensor and _HAS_FRAME_TENSOR:
                return [], [], [], FrameTensor(frames=[], fps=fps)
            return [], [], [], []
        
        #################
        # time_len = FCOUNT/ FPS
        # assert end_sec <= time_len, f"视频时长为 {time_len} 秒，结束时间戳 {end_sec} 超出范围"
        #################
        start_idx = min(round(FPS * start_sec) if start_sec else 0, int(FCOUNT - 1))
        end_idx = min(round(FPS * end_sec) if end_sec else int(FCOUNT - 1), int(FCOUNT - 1))
        
        frame_idx = [
            int(i + ii * FPS / fps + FPS / fps / 2)
            for i in range(start_idx, end_idx + 1, round(FPS))
            for ii in range(round(fps))
        ]
        frame_idx = uniform_sample(
            frame_idx, num_frames)[0] if num_frames is not None else frame_idx
        if len(frame_idx) == 0:
            fcap.release()
            logger.error(f"没有采样到任何帧，请检查输入的时间戳和帧数 {start_sec}, {end_sec}, {num_frames}")
            if to_frame_tensor and _HAS_FRAME_TENSOR:
                return [], [], [], FrameTensor(frames=[], fps=fps)
            return [], [], [], []
        frame = fcap.set(cv2.CAP_PROP_POS_FRAMES, float(frame_idx[0]))
        suc, frame = fcap.read()
        if not suc:
            logger.error(f"无法打开视频流，fcap.read() 失败. input: {vpath} or mp4_bytes")
            fcap.release()
            if to_frame_tensor and _HAS_FRAME_TENSOR:
                return [], [], [], FrameTensor(frames=[], fps=fps)
            return [], [], [], []
        res_frames, new_timestamps, real_timestamps, video_bytes = [], [], [], []
        res_list = []
        res_bytes_list = []
        ii = frame_idx[0]
        cur_time = 0
        while suc and ii <= frame_idx[-1]:
            if ii in frame_idx:
                if apply_blur:
                    frame = blur_bottom_percentage(frame, percentage=0.15, blur_strength=91)
                frame = cv2.cvtColor(
                    frame, cv2.COLOR_BGR2RGB
                )  # add this to make consistent with PIL.Image
                if to_base64:
                    imgByteArr = io.BytesIO()
                    Image.fromarray(frame).convert('RGB').save(imgByteArr,
                                                            format='JPEG')
                    img_bytes = imgByteArr.getvalue()
                    encode_img = base64.b64encode(img_bytes)
                    encode_img = str(encode_img, encoding='utf-8')
                    video_bytes.append(encode_img)
                    res_dict = {}
                    res_dict['frame'] = encode_img
                    res_dict['real_timestamps'] = round(ii / FPS, 1)
                    res_dict['new_timestamps'] = cur_time  # 现在的 视频下的 timestamp
                    res_bytes_list.append(res_dict)
                if to_pilimg:
                    frame_pil = Image.fromarray(frame)
                    res_frames.append(frame_pil)
                    res_dict = {}
                    res_dict['frame'] = frame_pil
                    res_dict['real_timestamps'] = round(ii / FPS, 1)
                    res_dict['new_timestamps'] = cur_time  # 现在的 视频下的 timestamp
                    res_list.append(res_dict)
                if to_tensor: # 这个方法 貌似 更慢了， 不要用，也可以理解，totensor 会很大
                    # 将 frame (numpy array) 转换为 tensor
                    # frame shape: (H, W, 3) -> tensor shape: (3, H, W)
                    frame_tensor = torch.from_numpy(frame).float() / 255.0
                    frame_tensor = frame_tensor.permute(2, 0, 1)  # HWC -> CHW
                    
                    res_dict = {}
                    res_dict['frame'] = frame_tensor
                    res_dict['real_timestamps'] = round(ii / FPS, 1)
                    res_dict['new_timestamps'] = cur_time  # 现在的 视频下的 timestamp
                    res_list.append(res_dict)
                
                real_timestamps.append(round(ii / FPS, 1))
                new_timestamps.append(round(cur_time, 1))
                cur_time += 1 / fps
            suc, frame = fcap.read()
            if not suc:
                logger.error(f"无法打开视频流，fcap.read() 失败. input: {vpath} or {mp4_bytes}")
                break
            ii += 1
        fcap.release()
        
        # 如果需要返回 FrameTensor 作为第4个元素
        if to_frame_tensor and _HAS_FRAME_TENSOR:
            if len(res_list) > 0 or len(res_bytes_list) > 0:
                # 使用 res_list 或 res_bytes_list 创建 FrameTensor
                dict_list = res_bytes_list if to_base64 else res_list
                frame_tensor = FrameTensor.from_dict_list(
                    dict_list=dict_list,
                    fps=fps,
                    original_fps=FPS if 'FPS' in locals() else None,
                )
            else:
                return [], [], [], FrameTensor(frames=[], fps=fps)
            
            if DEBUG_ENABLED:
                elapsed = time.time() - start_time
                logger.debug(f"[视频抽取] {vpath or 'bytes'}: 抽取 {frame_tensor.num_frames} 帧, 耗时 {elapsed:.3f}秒")
            
            return res_frames, new_timestamps, real_timestamps, frame_tensor
        
        # 原始返回格式
        if not to_base64:
            return res_frames, new_timestamps, real_timestamps, res_list
        else:
            return res_frames, new_timestamps, real_timestamps, res_bytes_list
    except Exception as e:
        logger.error(f"发生错误: {e}")
        if to_frame_tensor and _HAS_FRAME_TENSOR:
            return [], [], [], FrameTensor(frames=[], fps=fps)
        return [], [], [], []
    finally:
        # 确保临时文件被删除
        if mp4_bytes and tmp_file_path and os.path.exists(tmp_file_path):
            os.unlink(tmp_file_path)

def check_video(vpath=None,
                mp4_bytes=None,
                tmp_dir='/user/tmp'):
    if vpath is not None and mp4_bytes is not None:
        raise ValueError("只能指定 vpath 或 mp4_bytes 中的一个，不能同时指定两者。")
    if vpath is None and mp4_bytes is None:
        raise ValueError("必须指定 vpath 或 mp4_bytes 中的一个。")

    try:
        if vpath is not None:
            fcap = cv2.VideoCapture(vpath)
        elif mp4_bytes is not None:
            with tempfile.NamedTemporaryFile(suffix=".mp4", delete=False,dir=tmp_dir) as tmp_file:
                tmp_file.write(mp4_bytes)
                tmp_file_path = tmp_file.name

            fcap = cv2.VideoCapture(tmp_file_path)

        if not fcap.isOpened():
            fcap.release()
            logger.error(f"无法打开视频流，请检查输入的路径或字节数据是否有效. input: {vpath} or {mp4_bytes}")
            return False
        FPS = fcap.get(cv2.CAP_PROP_FPS)
        FCOUNT = fcap.get(cv2.CAP_PROP_FRAME_COUNT)
        #################
        # time_len = FCOUNT/ FPS
        # assert end_sec <= time_len, f"视频时长为 {time_len} 秒，结束时间戳 {end_sec} 超出范围"
        #################
        frame_idx = [
            int(i)
            for i in range(0, int(FCOUNT - 1), round(FPS))
        ]
        if len(frame_idx) == 0:
            fcap.release()
            return False
        frame = fcap.set(cv2.CAP_PROP_POS_FRAMES, float(frame_idx[0]))
        suc, frame = fcap.read()
        if not suc:
            fcap.release()
            return False
        fcap.release()
        return True
    except Exception as e:
        logger.error(f"发生错误: {e}")
        fcap.release()
        return False
    finally:
        if mp4_bytes and tmp_file_path and os.path.exists(tmp_file_path):
            os.unlink(tmp_file_path)

def downsample_frames(frames, original_fps, target_fps=1):
    """
    将帧列表按照目标帧率进行下采样。
    
    参数:
        frames: 帧列表
        original_fps: 原始帧率
        target_fps: 目标帧率
        
    返回:
        下采样后的帧列表
    """
    # 计算下采样间隔
    # if 不能整除，则直接 raise ValueError
    if original_fps % target_fps != 0:
        raise ValueError("目标帧率不能整除原始帧率")
    interval = max(1, int(original_fps / target_fps))

    downsampled_frames = frames[::interval]
    return downsampled_frames

import os, io, math, random, tempfile, warnings, base64
from typing import List, Tuple
from PIL import Image

def blur_bottom_percentage(frame_np, *, percentage=0.15, blur_strength=91):
    """对 frame_np (H,W,C,BGR) 底部一定比例做高斯模糊。"""
    if cv2 is None:
        raise RuntimeError("apply_blur=True 需要安装 opencv-python")
    h = frame_np.shape[0]
    split = int(h * (1 - percentage))
    top, bottom = frame_np[:split], frame_np[split:]
    bottom = cv2.GaussianBlur(bottom, (blur_strength, blur_strength), 0)
    return cv2.vconcat([top, bottom])

def uniform_sample(seq: List[int], num: int):
    """从 seq 等距均匀采样 num 个元素"""
    if num >= len(seq):
        return seq, list(range(len(seq)))
    step = len(seq) / num
    return [seq[int(i * step + step / 2)] for i in range(num)], list(range(num))

try:
    from torchcodec.decoders import VideoDecoder
    from torchcodec.samplers import clips_at_regular_timestamps
except:
    VideoDecoder = None
    clips_at_regular_timestamps = None

try:                      # 仅 blur 时才需 OpenCV
    import cv2
except ImportError:
    cv2 = None
    
import torch
import numpy as np
RGBTensor = torch.Tensor          # alias: [3,H,W] uint8 on cpu/cuda
# from __future__ import annotations
import io, os, tempfile, warnings
from pathlib import Path
from typing import Union

# 移除频繁的内存清理函数，避免性能损失

def check_video_torchcodec(
    vpath: str | Path | None = None,
    mp4_bytes: bytes | io.BufferedIOBase | None = None,
) -> bool:
    """
    使用 TorchCodec 进行视频可读性检测：
    1. 路径是否存在（如果提供路径）
    2. 能否成功构造 VideoDecoder？
    3. metadata 是否给出合法 FPS / num_frames？
    4. 能否解码首帧？
    """
    if (vpath is None) == (mp4_bytes is None):
        raise ValueError("必须且只能提供 vpath 或 mp4_bytes 其中一个")

    # 1. 先检查路径是否存在
    if vpath is not None:
        path_obj = Path(vpath)
        if not path_obj.exists():
            warnings.warn(f"视频文件不存在: {vpath}")
            return False
        if not path_obj.is_file():
            warnings.warn(f"路径不是文件: {vpath}")
            return False

    source: Union[str, Path, bytes, io.BufferedIOBase]
    source = vpath if vpath is not None else mp4_bytes

    dec = None
    try:
        dec = VideoDecoder(source, device="cpu")
        meta = dec.metadata
        if not meta.num_frames or meta.num_frames <= 0:
            warnings.warn(f"num_frames <= 0 for {vpath}")
            return False
        if not meta.average_fps or meta.average_fps <= 0:
            warnings.warn(f"average_fps invalid for {vpath}")
            return False

        first = dec.get_frames_at(indices=[0])
        result = first.data.numel() > 0
        
        # 立即释放帧数据
        del first
        return result

    except Exception as err:
        warnings.warn(f"check_video failed: {err} for {vpath}")
        return False
    finally:
        # 确保decoder被正确释放
        if dec is not None:
            try:
                del dec
            except:
                pass

def _blur_bottom(img_hwc: torch.Tensor, p: float = .15, k: int = 91) -> torch.Tensor:
    """对下 p% 高斯模糊；img 为 (H,W,3) uint8 CPU Tensor。"""
    if cv2 is None:
        raise RuntimeError("apply_blur=True 需要 pip install opencv-python")
    h = img_hwc.shape[0]
    split = int(h * (1 - p))
    top, bottom = img_hwc[:split].numpy(), img_hwc[split:].numpy()
    bottom = cv2.GaussianBlur(bottom, (k, k), 0)
    result = torch.from_numpy(cv2.vconcat([top, bottom]))
    
    # 清理临时变量
    del top, bottom
    return result

def _tensor_to_rgb_np(t: torch.Tensor) -> np.ndarray:
    """
    t: [3, H, W] uint8, device=cpu  →  np.ndarray [H, W, 3]
    无拷贝视图；若在 cuda，上层先 .cpu() 再传进来
    """
    return t.permute(1, 2, 0).contiguous().numpy()

def torchcodec_extract_frames_fps(
    source: Union[str, Path, bytes, io.BufferedIOBase],
    *,
    fps: float = 1.,
    num_frames: int | None = None,
    start_sec: float | None = None,
    end_sec: float | None = None,
    device: str = "cpu",                 # "cuda" 可用 NVDEC
    to_pil: bool = True,
    to_base64: bool = False,
    to_frame_tensor: bool = False,
    apply_blur: bool = False,
) -> Tuple[List[Union[Image.Image, RGBTensor, str]],
           List[float], List[float], List[dict]]:
    """
    根据 fps / num_frames 均匀采样并返回 4 个列表（与旧 API 保持一致）。
    - source 支持 本地路径 / URL / bytes / BytesIO，见官方 docs。
    - device="cuda" 时若 GPU 支持 NVDEC，解码与色彩变换均走显卡。
    
    改进版本：添加了内存管理和垃圾回收机制
    """
    # 应用全局输出格式设置（如果有的话）
    # 注意：torchcodec使用to_pil而不是to_pilimg
    to_base64_orig, to_pil, to_tensor_orig = _apply_global_output_format(to_base64, to_pil, False)
    # 对于torchcodec，to_tensor实际上意味着返回原始tensor（不是to_pilimg也不是to_base64）
    if to_tensor_orig:
        to_pil = False
        to_base64 = False
    else:
        to_base64 = to_base64_orig
    
    if to_base64 and not to_pil:
        raise ValueError("to_base64 依赖 PIL，需先把 to_pil=True")
    
    dec = None
    clips = None
    frames = None
    pts = None
    
    try:
        dec = VideoDecoder(source, device=device)
        meta = dec.metadata
        fps_src = meta.average_fps or 30.                 # fallback
        if fps_src <= 0 or meta.num_frames <= 0:
            warnings.warn(f"invalid metadata {meta}")
            if to_frame_tensor and _HAS_FRAME_TENSOR:
                return FrameTensor(frames=[], fps=fps)
            return [], [], [], []

        # ---- 采样索引 ----
        # 官方 time-based sampler：可避免变帧率时偏采样
        # 用"clip = 1 帧"技巧：把 clip 当作单帧采样器
        clips = clips_at_regular_timestamps(
            dec,
            seconds_between_clip_starts=1.0 / fps,
            num_frames_per_clip=1,                # ← 每 clip 只要 1 帧
            sampling_range_start=start_sec,
            sampling_range_end=end_sec,
            seconds_between_frames=None,          # 单帧可省略
            policy="error",
        )
        # FrameBatch → [N, 3, H, W]  + 真正 PTS（秒）
        frames = clips.data.squeeze(1)          # 去掉 num_frames_per_clip 维
        pts    = clips.pts_seconds.squeeze(1)   # 形状变成 [N]

        if frames.numel() == 0:
            if to_frame_tensor and _HAS_FRAME_TENSOR:
                return FrameTensor(frames=[], fps=fps)
            return [], [], [], []
            
        # 立即释放clips对象以减少内存占用
        del clips
        clips = None
        
    except Exception as e:
        logger.error(f"发生错误: {e}")
        if to_frame_tensor and _HAS_FRAME_TENSOR:
            return FrameTensor(frames=[], fps=fps)
        return [], [], [], []
    finally:
        # 确保decoder被正确释放
        if dec is not None:
            try:
                del dec
            except:
                pass
        if clips is not None:
            try:
                del clips
            except:
                pass
    
    out_frames, new_ts, real_ts, extra = [], [], [], []

    try:
        # 将 pts 提前转 list，避免循环里重复 dtype → python float
        pts_list = pts.tolist()
        
        # 立即释放pts tensor
        del pts
        pts = None

        for idx, (chw, ts_real) in enumerate(zip(frames, pts_list)):
            # 移动到正确的设备（如果需要）
            if device != "cpu" and chw.device.type == "cpu":
                chw = chw.to(device)
            elif device == "cpu" and chw.device.type != "cpu":
                chw = chw.cpu()
            
            # ① (可选) blur：OpenCV 期望 HWC，所以先转 numpy
            np_img = None
            if apply_blur:
                # 确保在CPU上进行blur操作
                chw_cpu = chw.cpu() if chw.device.type != "cpu" else chw
                np_img = _tensor_to_rgb_np(chw_cpu)
                np_img = _blur_bottom(torch.from_numpy(np_img)).numpy()
                del chw_cpu  # 清理临时变量

            # ② 按需输出格式
            if to_base64:
                # 直接用 cv2.imencode → bytes，比 PIL + BytesIO 快一倍以上
                img_np = np_img if np_img is not None else _tensor_to_rgb_np(chw.cpu() if chw.device.type != "cpu" else chw)
                ok, buf = cv2.imencode(".jpg", cv2.cvtColor(img_np, cv2.COLOR_RGB2BGR))
                data = base64.b64encode(buf)
                data = str(data, encoding='utf-8')
                out_frames.append(data)
                del buf, img_np  # 立即清理

            elif to_pil:
                img_np = np_img if np_img is not None else _tensor_to_rgb_np(chw.cpu() if chw.device.type != "cpu" else chw)
                out_frames.append(Image.fromarray(img_np, mode="RGB"))
                del img_np  # 立即清理

            else:   # 返回 Torch Tensor；保持 CHW，在 CPU or GPU 都可
                # 创建tensor的副本避免引用原始数据
                tensor_copy = chw.clone().detach()
                out_frames.append(tensor_copy)

            # 清理临时变量
            if np_img is not None:
                del np_img

            # ③ 时间戳
            real_ts.append(round(ts_real, 3))
            # 用上一帧 real_ts 差值推算更稳；简化起见仍用 idx / fps
            new_ts.append(round(idx / fps, 3))

            extra.append({
                "frame": out_frames[-1],
                "new_timestamps": new_ts[-1],
                "real_timestamps": real_ts[-1]
            })
            
            # 移除频繁的垃圾回收，避免性能损失

    finally:
        # 最终清理
        if frames is not None:
            try:
                del frames
            except:
                pass
        if pts is not None:
            try:
                del pts
            except:
                pass

    # ④ 循环结束后再统一 return
    # 如果需要返回 FrameTensor
    if to_frame_tensor and _HAS_FRAME_TENSOR:
        if len(extra) > 0:
            frame_tensor = FrameTensor.from_dict_list(
                dict_list=extra,
                fps=fps,
                original_fps=None  # torchcodec 不容易获取原始 fps
            )
            return frame_tensor
        else:
            return FrameTensor(frames=[], fps=fps)
    
    return out_frames, new_ts, real_ts, extra


def ffmpeg_check_video(
    source: Union[str, Path, bytes, io.BufferedIOBase],
) -> bool:
    """
    使用 FFmpeg (ffprobe) 命令行工具检查视频是否可读。
    此方法非常可靠，能处理多种视频格式，但性能开销比 torchcodec 或 opencv 高。
    """
    # 1. 输入验证
    if isinstance(source, (str, Path)):
        if not Path(source).exists():
            warnings.warn(f"视频路径不存在: {source}")
            return False
    elif not source:  # 捕获 None 或空字节
        return False

    temp_dir = None
    input_path = str(source) if not isinstance(source, (bytes, io.BufferedIOBase)) else None

    try:
        # 2. 如果源是字节流，则写入临时文件
        if input_path is None:
            temp_dir = tempfile.TemporaryDirectory(prefix="ffmpeg_check_")
            input_path = os.path.join(temp_dir.name, "input.mp4")
            with open(input_path, "wb") as f:
                f.write(source.read() if isinstance(source, io.BufferedIOBase) else source)

        # 3. 构建并执行 ffprobe 命令
        import subprocess
        cmd = ['ffprobe', '-v', 'error', '-i', input_path]
        
        result = subprocess.run(
            cmd,
            stdout=subprocess.DEVNULL, 
            stderr=subprocess.DEVNULL
        )
        
        # 4. 检查返回码
        return result.returncode == 0

    except FileNotFoundError:
        warnings.warn("ffprobe 未安装或不在系统 PATH 中。")
        return False
    except Exception as e:
        warnings.warn(f"ffmpeg_check_video 执行时发生错误: {e}")
        return False
    finally:
        # 5. 清理临时目录
        if temp_dir:
            temp_dir.cleanup()


def ffmpeg_extract_frames_fps(
    vpath: Union[str, Path] = None,
    mp4_bytes: Union[bytes, io.BufferedIOBase] = None,
    num_frames: int = None,
    fps: float = 1.0,
    start_sec: float = None,
    end_sec: float = None,
    to_base64: bool = False,
    to_pilimg: bool = True,
    to_tensor: bool = False,
    to_frame_tensor: bool = False,
    tmp_dir: str = '/user/xuxingjing/tmp',
    apply_blur: bool = False,
) -> Tuple[List[Union[Image.Image, str]], List[float], List[float], List[dict]]:
    """
    使用 FFmpeg 命令行工具抽帧，作为 TorchCodec/OpenCV 的备选方案。
    - 优点: 兼容性极强，能处理各种疑难视频格式。
    - 缺点: 涉及磁盘I/O，性能相对较低。
    """
    # 应用全局输出格式设置（如果有的话）
    to_base64, to_pilimg, to_tensor = _apply_global_output_format(to_base64, to_pilimg, to_tensor)
    
    # 参数兼容性处理
    if vpath is not None and mp4_bytes is not None:
        raise ValueError("只能指定 vpath 或 mp4_bytes 中的一个，不能同时指定两者。")
    if vpath is None and mp4_bytes is None:
        raise ValueError("必须指定 vpath 或 mp4_bytes 中的一个。")
    
    # 检查文件存在性
    if vpath is not None and not Path(vpath).exists():
        warnings.warn(f"视频文件不存在: {vpath}")
        if to_frame_tensor and _HAS_FRAME_TENSOR:
            return FrameTensor(frames=[], fps=fps)
        return [], [], [], []

    temp_dir = tempfile.TemporaryDirectory(prefix="ffmpeg_frames_", dir=tmp_dir)
    temp_video_path = None
    
    try:
        if mp4_bytes is not None:
            # 如果是字节流, 写入临时文件
            temp_video_path = os.path.join(temp_dir.name, "input.mp4")
            with open(temp_video_path, "wb") as f:
                if isinstance(mp4_bytes, io.BufferedIOBase):
                    f.write(mp4_bytes.read())
                else:
                    f.write(mp4_bytes)
            input_path = temp_video_path
        else:
            input_path = str(vpath)

        output_pattern = os.path.join(temp_dir.name, "%06d.jpg")

        # 构建 FFmpeg 命令
        cmd = ['ffmpeg', '-hide_banner', '-loglevel', 'error']
        
        # 输入选项
        if start_sec is not None:
            cmd.extend(['-ss', str(start_sec)])
        cmd.extend(['-i', input_path])
        
        # 输出选项
        if end_sec is not None:
            cmd.extend(['-to', str(end_sec - start_sec if start_sec is not None else end_sec)])

        # 视频过滤器
        video_filters = f"fps={fps}"
        if apply_blur:
            # video_filters += ",gblur=sigma=20:steps=1" # 这是一个简单的模糊示例，可以根据需要调整
            raise ValueError("blur not supported in ffmpeg")
            
        cmd.extend(['-vf', video_filters])
        cmd.extend(['-q:v', '2']) # 高质量JPEG
        cmd.append(output_pattern)
        
        # 执行命令
        import subprocess
        subprocess.run(cmd, check=True)

        # 读取输出的帧
        out_frames, new_ts, real_ts, extra = [], [], [], []
        frame_files = sorted(os.listdir(temp_dir.name))
        frame_files = [f for f in frame_files if f.endswith(".jpg")]
        
        # 如果指定了num_frames，进行采样
        if num_frames is not None and len(frame_files) > num_frames:
            sampled_files, _ = uniform_sample(frame_files, num_frames)
            frame_files = sampled_files
        
        res_list = []
        res_bytes_list = []
        
        for idx, filename in enumerate(frame_files):
            frame_path = os.path.join(temp_dir.name, filename)
            current_time = idx / fps
            
            if to_base64:
                # 直接读取JPEG文件并转为base64
                with open(frame_path, 'rb') as f:
                    img_bytes = f.read()
                encode_img = base64.b64encode(img_bytes).decode('utf-8')
                out_frames.append(encode_img)
                
                res_dict = {
                    'frame': encode_img,
                    'real_timestamps': round(current_time, 3),
                    'new_timestamps': round(idx / fps, 3)
                }
                res_bytes_list.append(res_dict)
            
            if to_pilimg:
                # 加载为PIL Image
                img = Image.open(frame_path).convert("RGB")
                if not to_base64:  # 避免重复添加
                    out_frames.append(img)
                
                res_dict = {
                    'frame': img,
                    'real_timestamps': round(current_time, 3),
                    'new_timestamps': round(idx / fps, 3)
                }
                res_list.append(res_dict)
            
            if to_tensor:
                # 加载为tensor
                img = Image.open(frame_path).convert("RGB")
                frame_array = np.array(img)
                
                # 转换为tensor: (H, W, 3) -> (3, H, W)
                frame_tensor_data = torch.from_numpy(frame_array).float() / 255.0
                frame_tensor_data = frame_tensor_data.permute(2, 0, 1)
                
                if not to_base64 and not to_pilimg:  # 避免重复添加
                    out_frames.append(frame_tensor_data)
                    
                res_dict = {
                    'frame': frame_tensor_data,
                    'real_timestamps': round(current_time, 3),
                    'new_timestamps': round(idx / fps, 3)
                }
                res_list.append(res_dict)

            
            new_ts.append(round(current_time, 3))
            # FFmpeg抽帧不直接提供原始时间戳，这里用计算值代替
            real_ts.append(round((start_sec or 0) + current_time, 3))

        # 如果需要返回 FrameTensor
        if to_frame_tensor and _HAS_FRAME_TENSOR:
            if len(res_list) > 0 or len(res_bytes_list) > 0:
                dict_list = res_bytes_list if to_base64 else res_list
                frame_tensor = FrameTensor.from_dict_list(
                    dict_list=dict_list,
                    fps=fps,
                    original_fps=None  # ffmpeg 不容易获取原始 fps
                )
                return frame_tensor
            else:
                return FrameTensor(frames=[], fps=fps)
        
        # 返回兼容的格式
        if to_base64:
            return out_frames, new_ts, real_ts, res_bytes_list
        else:
            return out_frames, new_ts, real_ts, res_list

    except Exception as e:
        warnings.warn(f"ffmpeg_extract_frames_fps 发生错误: {e}")
        if to_frame_tensor and _HAS_FRAME_TENSOR:
            return FrameTensor(frames=[], fps=fps)
        return [], [], [], []
    finally:
        # 清理临时目录及其内容
        temp_dir.cleanup()

import subprocess


def ffmpeg_segment_extract_frames_fps(vpath=None,
                                      mp4_bytes=None,
                                      num_frames=None,
                                      fps=1.0,
                                      start_sec=None,
                                      end_sec=None,
                                      to_base64=False,
                                      to_pilimg=True,
                                      to_tensor=False,
                                      to_frame_tensor=False,
                                      apply_blur=False):
    """使用FFmpeg Segment方式提取视频帧 - 性能最优的方案
    
    与opencv_extract_frames_fps完全兼容的接口，使用FFmpeg将视频切分为图片序列。
    性能测试显示，ffmpeg_segment + to_base64是最快且最省内存的组合。
    """
    # 应用全局输出格式设置（如果有的话）
    to_base64, to_pilimg, to_tensor = _apply_global_output_format(to_base64, to_pilimg, to_tensor)
    
    if DEBUG_ENABLED:
        start_time = time.time()
        
    if vpath is not None and mp4_bytes is not None:
        raise ValueError("只能指定 vpath 或 mp4_bytes 中的一个，不能同时指定两者。")
    if vpath is None and mp4_bytes is None:
        raise ValueError("必须指定 vpath 或 mp4_bytes 中的一个。")

    temp_dir_obj = tempfile.TemporaryDirectory(prefix="ffmpeg_segment_")
    tmp_file_path = None
    
    try:
        # 处理字节数据的情况
        if mp4_bytes is not None:
            tmp_file_path = os.path.join(temp_dir_obj.name, "input.mp4")
            with open(tmp_file_path, 'wb') as f:
                f.write(mp4_bytes)
            video_path_to_check = tmp_file_path
        else:
            video_path_to_check = vpath
        
        # 使用ffprobe获取视频信息（同时获取format级别的duration）
        probe_cmd = [
            'ffprobe', '-v', 'error',
            '-select_streams', 'v:0',
            '-show_entries', 'stream=width,height,r_frame_rate,nb_frames,duration:format=duration',
            '-of', 'json',
            video_path_to_check
        ]
        
        try:
            probe_result = subprocess.check_output(probe_cmd, stderr=subprocess.DEVNULL, text=True)
            probe_data = json.loads(probe_result)
            
            if not probe_data.get('streams'):
                logger.error(f"无法获取视频信息: {vpath or 'bytes'}")
                if to_frame_tensor and _HAS_FRAME_TENSOR:
                    return FrameTensor(frames=[], fps=fps)
                return [], [], [], []
            
            stream_info = probe_data['streams'][0]
            
            # 解析帧率
            fps_str = stream_info.get('r_frame_rate', '30/1')
            if '/' in fps_str:
                num, den = fps_str.split('/')
                video_fps = float(num) / float(den)
            else:
                video_fps = float(fps_str)
            
            # 获取总帧数和时长
            total_frames = int(stream_info.get('nb_frames', 0))
            duration = float(stream_info.get('duration', 0))
            
            # 如果stream级别没有duration，尝试从format级别获取
            if duration <= 0 and probe_data.get('format'):
                duration = float(probe_data['format'].get('duration', 0))
            
            # 对于WebM等流媒体格式，即使没有准确帧数也要继续处理
            # 只有当FPS无效或者确实无法获取任何信息时才返回空
            if video_fps <= 0:
                logger.warning(f"无效的FPS: {video_fps}, input: {vpath} or mp4_bytes")
                if to_frame_tensor and _HAS_FRAME_TENSOR:
                    return [], [], [], FrameTensor(frames=[], fps=fps)
                return [], [], [], []
            
            if DEBUG_ENABLED:
                # 如果没有帧数但有时长，估算帧数（用于日志）
                if total_frames <= 0 and duration > 0:
                    estimated_frames = int(duration * video_fps)
                    logger.info(f"WebM/流媒体格式，从时长估算帧数: {estimated_frames} (start_sec={start_sec}, end_sec={end_sec}, duration={duration:.2f}s, fps={video_fps:.2f})")
                
                # 即使没有准确的帧数，也继续处理（让FFmpeg处理）
                logger.info(f"视频信息: FPS={video_fps}, frames={total_frames}, start_sec={start_sec}, end_sec={end_sec}, duration={duration}, 继续处理...")
                
        except Exception as e:
            logger.error(f"ffprobe失败: {e}, input: {vpath} or mp4_bytes")
            if to_frame_tensor and _HAS_FRAME_TENSOR:
                return FrameTensor(frames=[], fps=fps)
            return [], [], [], []
        
        # 构建FFmpeg命令
        cmd = ['ffmpeg', '-hide_banner', '-loglevel', 'error']
        
        # 输入选项
        if start_sec is not None:
            cmd.extend(['-ss', str(start_sec)])
        
        cmd.extend(['-i', video_path_to_check])
        
        # 禁用字幕流（避免内嵌字幕被渲染）
        cmd.append('-sn')
        
        # 输出选项
        if end_sec is not None:
            if start_sec is not None:
                duration_sec = end_sec - start_sec
            else:
                duration_sec = end_sec
            cmd.extend(['-t', str(duration_sec)])
        
        # 视频过滤器 - 设置fps与分辨率（缩放到448p，高度固定为448，宽度按比例且为偶数）
        vf_filters = [f'fps={fps}', 'scale=-2:768']
        
        # 应用模糊效果（如果需要）
        if apply_blur:
            # 底部15%模糊：分离上下两部分，下部分模糊后再垂直拼接
            # boxblur radius: 10 = 轻微模糊, 20 = 中等模糊, 30+ = 强模糊
            print(f"apply_blur: {apply_blur}")
            vf_filters.append('split[top][bottom];[top]crop=iw:ih*0.85:0:0[top_crop];[bottom]crop=iw:ih*0.15:0:ih*0.85,boxblur=7:7[bottom_blur];[top_crop][bottom_blur]vstack')
        
        cmd.extend(['-vf', ','.join(vf_filters)])
        
        # 根据输出格式选择不同的文件格式
        if to_base64:
            # 对于base64，使用JPEG格式（压缩率高）
            cmd.extend(['-q:v', '2'])  # 高质量JPEG
            output_pattern = os.path.join(temp_dir_obj.name, 'frame_%05d.jpg')
        elif to_tensor:
            # 对于tensor，使用BMP格式（无损，快速）
            output_pattern = os.path.join(temp_dir_obj.name, 'frame_%05d.bmp')
        else:
            # 对于PIL，使用JPEG
            cmd.extend(['-q:v', '2'])
            output_pattern = os.path.join(temp_dir_obj.name, 'frame_%05d.jpg')
        
        cmd.append(output_pattern)
        
        # 执行FFmpeg命令
        try:
            subprocess.run(cmd, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        except subprocess.CalledProcessError as e:
            logger.error(f"FFmpeg segment失败: {e}, input: {vpath} or mp4_bytes")
            if to_frame_tensor and _HAS_FRAME_TENSOR:
                return FrameTensor(frames=[], fps=fps)
            return [], [], [], []
        
        # 读取生成的帧文件
        frame_files = sorted(Path(temp_dir_obj.name).glob('frame_*.jpg' if not to_tensor else 'frame_*.bmp'))
        
        # 如果指定了num_frames，进行采样
        if num_frames is not None and len(frame_files) > num_frames:
            sampled_files, _ = uniform_sample(frame_files, num_frames)
            frame_files = sampled_files
        
        res_frames = []
        new_timestamps = []
        real_timestamps = []
        res_list = []
        res_bytes_list = []
        
        for idx, frame_path in enumerate(frame_files):
            # 计算实际时间戳（需要加上起始时间偏置）
            current_time = (start_sec or 0) + idx / fps
            
            if to_base64:
                # 直接读取JPEG文件并转为base64
                with open(frame_path, 'rb') as f:
                    img_bytes = f.read()
                encode_img = base64.b64encode(img_bytes).decode('utf-8')
                
                res_dict = {
                    'frame': encode_img,
                    'real_timestamps': round(current_time, 1),
                    'new_timestamps': round(idx / fps, 1)
                }
                res_bytes_list.append(res_dict)
                
            if to_pilimg:
                # 加载为PIL Image
                with Image.open(frame_path) as img:
                    frame_pil = img.copy().convert('RGB')
                res_frames.append(frame_pil)
                
                res_dict = {
                    'frame': frame_pil,
                    'real_timestamps': round(current_time, 1),
                    'new_timestamps': round(idx / fps, 1)
                }
                res_list.append(res_dict)
                
            if to_tensor:
                # 加载为tensor
                with Image.open(frame_path) as img:
                    frame_array = np.array(img.convert('RGB'))
                
                # 转换为tensor: (H, W, 3) -> (3, H, W)
                frame_tensor_data = torch.from_numpy(frame_array).float() / 255.0
                frame_tensor_data = frame_tensor_data.permute(2, 0, 1)
                
                res_dict = {
                    'frame': frame_tensor_data,
                    'real_timestamps': round(current_time, 1),
                    'new_timestamps': round(idx / fps, 1)
                }
                res_list.append(res_dict)
            
            real_timestamps.append(round(current_time, 1))
            new_timestamps.append(round(idx / fps, 1))
        
        # 如果需要返回FrameTensor
        if to_frame_tensor and _HAS_FRAME_TENSOR:
            if len(res_list) > 0 or len(res_bytes_list) > 0:
                dict_list = res_bytes_list if to_base64 else res_list
                frame_tensor = FrameTensor.from_dict_list(
                    dict_list=dict_list,
                    fps=fps,
                    original_fps=video_fps
                )
            else:
                frame_tensor = FrameTensor(frames=[], fps=fps)
            
            if DEBUG_ENABLED:
                elapsed = time.time() - start_time
                logger.debug(f"[FFmpeg Segment] {vpath or 'bytes'}: 抽取 {len(frame_files)} 帧, 耗时 {elapsed:.3f}秒")
            
            return res_frames, new_timestamps, real_timestamps, frame_tensor
        
        # 原始返回格式
        if DEBUG_ENABLED:
            elapsed = time.time() - start_time
            logger.debug(f"[FFmpeg Segment] {vpath or 'bytes'}: 抽取 {len(frame_files)} 帧, 耗时 {elapsed:.3f}秒")
        
        if to_base64:
            return res_frames, new_timestamps, real_timestamps, res_bytes_list
        else:
            return res_frames, new_timestamps, real_timestamps, res_list
            
    except Exception as e:
        logger.error(f"ffmpeg_segment_extract_frames_fps 发生错误: {e}, input: {vpath} or mp4_bytes")
        if to_frame_tensor and _HAS_FRAME_TENSOR:
            return FrameTensor(frames=[], fps=fps)
        return [], [], [], []
        
    finally:
        # 清理临时目录
        temp_dir_obj.cleanup()


def video_has_audio_stream(video_path: str) -> bool:
    """
    快速检测视频文件是否包含音频流（使用 ffprobe，只读元数据，几乎瞬间完成）
    
    参数:
        video_path: 视频文件路径
        
    返回:
        bool: True 如果有音频流，False 如果没有
    """
    try:
        cmd = [
            'ffprobe',
            '-v', 'quiet',
            '-select_streams', 'a',  # 只查找音频流
            '-show_entries', 'stream=codec_type',
            '-of', 'csv=p=0',
            video_path
        ]
        result = subprocess.run(cmd, capture_output=True, text=True, timeout=5)
        # 如果有音频流，输出会包含 "audio"
        return 'audio' in result.stdout
    except Exception as e:
        logger.debug(f"video_has_audio_stream 检测失败: {e}")
        return False  # 检测失败时返回 False，让后续逻辑处理


def extract_audio_from_video(
    video_path: str,
    start_sec: float = None,
    end_sec: float = None,
    check_audio_stream: bool = True
) -> bytes:
    """
    从视频文件中抽取音频，返回单声道16kHz的WAV字节流。
    
    参数:
        video_path: 视频文件路径
        start_sec: 开始时间（秒），None表示从头开始
        end_sec: 结束时间（秒），None表示到末尾
        check_audio_stream: 是否先检测音频流（默认True，可快速跳过无音频视频）
        
    返回:
        bytes: WAV格式的音频字节流，单声道16kHz；无音频时返回空 bytes
    """
    # 快速检测：如果视频没有音频流，直接返回空
    if check_audio_stream and not video_has_audio_stream(video_path):
        logger.debug(f"视频无音频流，跳过提取: {video_path}")
        return b''
    
    try:
        # 抑制librosa的警告信息
        import warnings
        with warnings.catch_warnings():
            warnings.filterwarnings("ignore", category=FutureWarning)
            warnings.filterwarnings("ignore", category=UserWarning, message=".*PySoundFile failed.*")
            
            # 计算实际的duration参数
            duration_param = end_sec - start_sec if end_sec is not None and start_sec is not None else None
            
            if DEBUG_ENABLED:
                logger.debug(f"librosa.load params: offset={start_sec}, duration={duration_param}")
            
            # 使用librosa加载音频，自动处理各种视频/音频格式
            y, sr = librosa.load(
                video_path,
                sr=16000,  # 重采样到16kHz
                mono=True,  # 转换为单声道
                offset=start_sec,
                duration=duration_param
            )
        
        if len(y) == 0:
            return b''
            
        # 使用soundfile将numpy数组转换为WAV字节流
        audio_buffer = io.BytesIO()
        sf.write(audio_buffer, y, 16000, format='WAV')
        audio_bytes = audio_buffer.getvalue()
        audio_buffer.close()
        
        return audio_bytes
        
    except Exception as e:
        # 使用 debug 级别，因为视频可能没有音频轨道，这是预期情况
        logger.debug(f"extract_audio_from_video 发生错误（视频可能无音频轨道）: {e}")
        return b''


def extract_audio_segment(
    audio_path: str,
    start_sec: float = None,
    end_sec: float = None
) -> bytes:
    """
    从音频文件中抽取指定时间段的音频，返回单声道16kHz的WAV字节流。
    
    参数:
        audio_path: 音频文件路径（支持wav、mp3、flac等格式）
        start_sec: 开始时间（秒），None表示从头开始
        end_sec: 结束时间（秒），None表示到末尾
        
    返回:
        bytes: WAV格式的音频字节流，单声道16kHz
    """
    try:
        # 抑制librosa的警告信息
        import warnings
        with warnings.catch_warnings():
            warnings.filterwarnings("ignore", category=FutureWarning)
            warnings.filterwarnings("ignore", category=UserWarning, message=".*PySoundFile failed.*")
            
            # 计算实际的duration参数
            duration_param = end_sec - start_sec if end_sec is not None and start_sec is not None else None
            
            if DEBUG_ENABLED:
                logger.debug(f"librosa.load params: offset={start_sec}, duration={duration_param}")
            
            # 使用librosa加载音频，自动处理各种音频格式
            y, sr = librosa.load(
                audio_path,
                sr=16000,  # 重采样到16kHz
                mono=True,  # 转换为单声道
                offset=start_sec,
                duration=duration_param
            )
        
        if len(y) == 0:
            return b''
            
        # 使用soundfile将numpy数组转换为WAV字节流
        audio_buffer = io.BytesIO()
        sf.write(audio_buffer, y, 16000, format='WAV')
        audio_bytes = audio_buffer.getvalue()
        audio_buffer.close()
        
        return audio_bytes
        
    except Exception as e:
        logger.error(f"extract_audio_segment 发生错误: {e}")
        return b''

from typing import Optional
def check_static_video_in_range(
    video_file: str,
    start_time: float,
    end_time: float,
    segment_duration: int = 30,
    freeze_n: float = 0.03,
    freeze_d: float = 3,
    threshold: float = 0.4,
) -> Optional[bool]:
    """
    对 video_file 的 [start_time, end_time] 片段做 freezedetect 检测，判断是否"静态视频"。
    返回 True/False；出错返回 None。

    参数说明：
        freeze_n: 噪声阈值，越小越敏感（默认 0.03）
        freeze_d: 冻结持续时间阈值（秒），连续静止多久算冻结（默认 3 秒）
        threshold: 冻结片段占比阈值，超过则判定为静态视频（默认 0.4 即 40%）
    """
    try:
        if start_time is None or end_time is None:
            return None
        start_time = float(start_time)
        end_time = float(end_time)
        if end_time <= start_time:
            return None

        clip_duration = end_time - start_time
        num_segments = max(1, math.ceil(clip_duration / segment_duration))
        freeze_count = 0

        # Analyze the specified clip in segments
        for offset in range(0, int(clip_duration), segment_duration):
            cur_ss = start_time + offset
            cur_t = min(float(segment_duration), clip_duration - offset)
            if cur_t <= 0:
                break
            command = [
                "ffmpeg",
                "-hide_banner",
                "-ss",
                str(cur_ss),
                "-i",
                video_file,
                "-t",
                str(cur_t),
                "-vf",
                f"freezedetect=n={freeze_n}:d={freeze_d}",
                "-an",
                "-f",
                "null",
                "-",
            ]
            result = subprocess.run(command, capture_output=True, text=True)
            if "freezedetect" in (result.stderr or ""):
                freeze_count += 1

        freeze_percentage = freeze_count / num_segments
        return freeze_percentage >= threshold
    except Exception as e:
        print(f"Error checking static clip for {video_file} [{start_time}, {end_time}]: {e}")
        return None

# ========================================================================================
# 统一的视频帧提取接口 - 根据环境变量选择最优实现
# ========================================================================================

# 选择视频抽取方法：opencv（默认）, torchcodec, ffmpeg, ffmpeg_segment
VIDEO_EXTRACT_METHOD = os.environ.get('MB_VIDEO_EXTRACT_METHOD', 'open').lower()

# 根据环境变量选择具体实现
if VIDEO_EXTRACT_METHOD == 'torchcodec':
    extract_frames_fps = torchcodec_extract_frames_fps
    logger.info(f"[视频抽取] 使用方法: TorchCodec (GPU加速)")
elif VIDEO_EXTRACT_METHOD == 'ffmpeg':
    extract_frames_fps = ffmpeg_extract_frames_fps
    logger.info(f"[视频抽取] 使用方法: FFmpeg (管道模式)")
elif VIDEO_EXTRACT_METHOD == 'ffmpeg_segment':
    extract_frames_fps = ffmpeg_segment_extract_frames_fps
    logger.info(f"[视频抽取] 使用方法: FFmpeg Segment (性能最优)")
elif VIDEO_EXTRACT_METHOD == 'opencv':
    extract_frames_fps = opencv_extract_frames_fps
    logger.info(f"[视频抽取] 使用方法: OpenCV")
else:
    # 默认使用性能最优的 opencv_extract_frames_fps
    extract_frames_fps = opencv_extract_frames_fps
    logger.info(f"[视频抽取] 未知方法 '{VIDEO_EXTRACT_METHOD}'，使用默认: OpenCV")

# 显示全局输出格式设置（如果有）
if GLOBAL_OUTPUT_FORMAT:
    logger.info(f"[视频抽取] 全局输出格式: {GLOBAL_OUTPUT_FORMAT}")
    logger.info(f"[视频抽取] 注意：全局输出格式会覆盖所有函数参数")

# 导出统一接口，方便其他模块直接导入
__all__ = [
    'extract_frames_fps',  # 统一接口
    'opencv_extract_frames_fps',  # 具体实现
    'torchcodec_extract_frames_fps',
    'ffmpeg_extract_frames_fps', 
    'ffmpeg_segment_extract_frames_fps',
    'extract_audio_from_video',
    'extract_audio_segment',  # 新增：处理纯音频文件
    'check_video',
    'check_video_torchcodec',
    'ffmpeg_check_video',
    # 其他辅助函数
    'time_to_seconds',
    'floor_to_chunk',
    'ceil_to_chunk',
    'convert_timestamps_to_seconds',
    'blur_bottom_percentage',
    'uniform_sample',
    'downsample_frames',
]



def pad_audio_to_target_duration(audio_bytes: bytes, target_duration: float, target_sample_rate: int = 16000) -> bytes:
    """
    将音频填充到目标时长，如果音频不足则在末尾添加静音
    
    参数:
        audio_bytes (bytes): 输入的音频字节流
        target_duration (float): 目标时长（秒）
        target_sample_rate (int): 目标采样率，默认16000
        
    返回:
        bytes: 填充后的音频字节流
    """
    try:
        # 读取音频数据和采样率
        byte_io = io.BytesIO(audio_bytes)
        audio_data, sr = sf.read(byte_io)
        byte_io.close()

        # 如果读取的音频是多通道，则转换为单通道（取第一个通道）
        if audio_data.ndim > 1:
            audio_data = audio_data[:, 0]

        # 计算当前时长
        current_duration = len(audio_data) / sr
        
        # 如果当前时长已经大于等于目标时长，直接返回
        if current_duration >= target_duration:
            return audio_bytes

        # 计算需要填充的样本数
        target_samples = int(target_duration * target_sample_rate)
        current_samples = len(audio_data)
        
        # 如果采样率不匹配，需要重采样
        if sr != target_sample_rate:
            import librosa
            audio_data = librosa.resample(audio_data, orig_sr=sr, target_sr=target_sample_rate)
            current_samples = len(audio_data)

        # 如果仍然需要填充
        if current_samples < target_samples:
            padding_length = target_samples - current_samples
            pad_array = np.zeros(padding_length, dtype=audio_data.dtype)
            padded_audio = np.concatenate([audio_data, pad_array])
        else:
            padded_audio = audio_data

        # 写入填充后的音频数据到字节流
        out_io = io.BytesIO()
        sf.write(out_io, padded_audio, target_sample_rate, format='WAV')
        wav_bytes = out_io.getvalue()
        out_io.close()
        
        return wav_bytes
        
    except Exception as e:
        print(f'Warning: Failed to pad audio: {e}')
        return audio_bytes  # 如果填充失败，返回原始音频

if __name__ == '__main__':
    os.environ['MB_VIDEO_EXTRACT_METHOD'] = 'ffmpeg_segment'
    os.environ['MB_VIDEO_OUTPUT_FORMAT'] = 'to_base64'
    video_path = "/user/cuijunbo/dataset/video/FineVideo/20210313_Checking_out_Loc-nes_e2cff5b2.mp4"
    start_sec = 5
    end_sec = 315
    result = ffmpeg_segment_extract_frames_fps(
        vpath=video_path,
        fps=10.0,
        start_sec=start_sec,
        end_sec=end_sec,
        to_base64=True,
        to_pilimg=False,
        apply_blur=True
    )
    assert isinstance(result, tuple) and len(result) == 4, "提取视频帧失败"
    _, _, _, base64_or_dict_list = result
    assert base64_or_dict_list and len(base64_or_dict_list) > 0, "提取视频帧失败"
    video_frames_cache = base64_or_dict_list