from __future__ import annotations
import os
from modelbest_sdk.file_format.mbtable import MbTableIterator
from modelbest_sdk.dataset.thrift_wrapper.messages import Messages


def compute_video_path(dataset_name: str, wav_file_path: str = '') -> str:
    """
    dataset_name: 表格里某个数据集名字
    wav_file_path：原始audio messages中的 wav_path
    ret:  在知乎训练环境可以访问到的 video path
    如果已知一个数据集没有video，不应该调这个，直接raise
    可以hard code, 处理不了就raise
    需要每个数据集都验证是对的上的
    """
    wav_file_path = wav_file_path.split("###")[0]
    path_dict = {
        'voice.youtube-njt-video_2025-03-17_0-1709': '/mnt/data/user/tc_agi/njt/datasets/ytb-video-part',
        'voice.youtube-intern_2025-03-17_0-953': '/mnt/data/user/crawl-media',
        'voice.youtube-vript-long-videos-clips_2025-03-17_0-41': "/mnt/data/user/crawl-media"
    }

    if dataset_name in path_dict:
        if 'njt' in dataset_name:
            wav_file_path = wav_file_path.split('njt_youtube/')[-1]
            return os.path.join(path_dict[dataset_name], wav_file_path)
        else:
            return os.path.join(path_dict[dataset_name], wav_file_path)

    if 'netdisk' in dataset_name:
        wav_file_path = wav_file_path.replace(
            'ks3://download-data/', '/datasets/download-data/')
        return wav_file_path

    if 'bilibili' in dataset_name:
        wav_file_path = wav_file_path.replace(
            'ks3://external-data-bilibili/', '/datasets/external-data-bilibili/')
        return wav_file_path

    raise ValueError(f"数据集 '{dataset_name}' 没有视频或不支持")


def is_video_suffix(file_path: str) -> bool:
    """
    检查文件路径是否以视频后缀结尾。

    Args:
        file_path (str): 文件路径。

    Returns:
        bool: 如果是视频文件则返回 True，否则返回 False。
    """
    # comprehensive list of video suffixes
    # Using a set for efficient lookup
    video_suffix = {
        '3g2', '3gp', 'amv', 'apng', 'asf', 'avc', 'avi', 'avs', 'avs2',
        'cdxl', 'cgi', 'cif', 'dif', 'drc', 'dv', 'f4a', 'f4b', 'f4p', 'f4v',
        'flv', 'gif', 'gifv', 'h261', 'h263', 'h264', 'h265', 'h26l', 'hevc',
        'idf', 'ism', 'isma', 'ismv', 'j2k', 'm2ts', 'm4v', 'mj2', 'mjpeg',
        'mjpg', 'mka', 'mk3d', 'mks', 'mkv', 'mng', 'mod', 'mov', 'mp2', 'mp4',
        'mpe', 'mpeg', 'mpg', 'mpo', 'mpv', 'mts', 'mvi', 'mxf', 'nsv', 'obu',
        'ogg', 'ogv', 'psp', 'qt', 'qcif', 'rgb', 'rm', 'rmvb', 'roq', 'rrc',
        'svi', 'ts', 'v210', 'vc1', 'viv', 'vob', 'webm', 'wmv', 'xl', 'yuv',
        'yuv10'
    }
    suffix = file_path.split('.')[-1]
    return suffix.lower() in video_suffix


import re
from typing import Tuple


def _parse_video_clip_params(raw_path: str) -> Tuple[str, float]:
    """
    解析视频路径中的 clip 参数。
    
    输入格式: video/xxx.mp4###start=0&end=3600
    返回: (wav_file_path, start_offset)
    
    start_offset 用于在提取帧时作为时间偏置。
    """
    offset = 0.0
    if "###" in raw_path:
        parts = raw_path.split("###", 1)
        wav_file_path = parts[0]
        params_str = parts[1]
        # 解析 start=xxx
        match = re.search(r'start=(\d+(?:\.\d+)?)', params_str)
        if match:
            offset = float(match.group(1))
    else:
        wav_file_path = raw_path
    return wav_file_path, offset


def compute_video_path_thunlp(wav_file_path: str) -> Tuple[str, float]:
    """
    dataset_name: 表格里某个数据集名字
    wav_file_path：原始audio messages中的 wav_path
    ret:  (wav_file_path, offset) - wav_file_path 是 thunlp 训练环境可访问的路径，offset 是视频起始偏置
    如果已知一个数据集没有video，不应该调这个，直接raise
    可以hard code, 处理不了就raise
    需要每个数据集都验证是对的上的
    """
    
    # print(f"wav_file_path: {wav_file_path}")

    # 解析路径和偏置
    wav_file_path, offset = _parse_video_clip_params(wav_file_path)

    # inf_stream_train 数据集：已经是 thunlp 可访问路径
    if wav_file_path.startswith("/backup/user/wangtianran/dataset/"):
        return wav_file_path, offset

    if wav_file_path.startswith("/mnt/crawl-media"):
        wav_file_path = wav_file_path.replace(
            "/mnt/crawl-media", "/datasets/crawl-media")
    elif wav_file_path.startswith("obs://"):
        wav_file_path = wav_file_path.replace(
            "obs://", "/datasets/")
    elif wav_file_path.startswith("ks3://"):
        wav_file_path = wav_file_path.replace(
            "ks3://", "/datasets/")
    elif wav_file_path.startswith("video"):
        wav_file_path = f"/datasets/external-data-youtube/{wav_file_path}"

    if not os.path.exists(wav_file_path) and wav_file_path.startswith("/datasets/"):
        # 未找到，可能是一部分网盘的数据，放在了chenmoye的backup里 date:2025-11-28
        # TODO 这是一个暂时性的解决方案
        # /datasets/xxx → /backup/user/chenmoye/datasets/xxx
        wav_file_path = "/backup/user/chenmoye" + wav_file_path
    return wav_file_path, offset
