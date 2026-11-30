"""
Demo 处理器定义（用于子进程导入）
"""
from __future__ import annotations

from pathlib import Path
from typing import Tuple
from pydantic import BaseModel


class TextData(BaseModel):
    """文本数据模型"""
    content: str


class RichData(BaseModel):
    """富数据模型 - 包含文本和二进制数据

    用于展示 JSON vs msgpack 在处理 bytes 时的差异：
    - JSON: bytes 会被 base64 编码（文本表示，体积膨胀）
    - msgpack: bytes 直接存储（二进制格式，体积小）
    """
    content: str
    binary: bytes  # 二进制数据（如小图标、音频片段等）


class ProcessorWithParams:
    """带初始化参数的处理器（1→1）"""

    def __init__(self, prefix: str = ">>"):
        self.prefix = prefix

    def __call__(self, text: TextData) -> TextData:
        return TextData(content=f"{self.prefix} {text.content}")


class MergeProcessor:
    """多输入处理器（2→1）"""

    def __call__(self, text1: TextData, text2: TextData) -> TextData:
        return TextData(content=f"{text1.content} + {text2.content}")


class SplitProcessor:
    """单输入多输出（1→2）"""

    def __call__(self, text: TextData) -> Tuple[TextData, TextData]:
        words = text.content.split()
        mid = len(words) // 2
        return (
            TextData(content=" ".join(words[:mid]) if mid > 0 else ""),
            TextData(content=" ".join(words[mid:]))
        )


class PathProcessor:
    """Path 模式处理器（零拷贝）"""

    def __call__(self, input_path: Path, output_path: Path) -> None:
        content = input_path.read_text(encoding='utf-8')
        output_path.write_text(content.upper(), encoding='utf-8')


class EnrichProcessor:
    """富数据生成器（TextData → RichData）

    用于展示 JSON vs msgpack 在处理包含 bytes 的 BaseModel 时的差异
    """

    def __call__(self, text: TextData) -> RichData:
        # 生成一些二进制数据（模拟小图标、音频片段等）
        # 重复100次 + 添加模拟的"二进制图像数据"
        text_bytes = (text.content * 100).encode('utf-8')
        # 模拟二进制数据（如小图标的像素数据），使用可控的 bytes
        # 使用循环模式避免无效 UTF-8 序列问题
        image_like_bytes = bytes(
            [i % 256 for i in range(500)])  # 0-255 循环，500字节
        binary_data = text_bytes + b'\x00\xFF\x00\xFF' * \
            50 + image_like_bytes  # 增加更多二进制特征
        return RichData(content=text.content, binary=binary_data)


class MultiEnvProcessor:
    """多环境处理器（使用独立虚拟环境的 emoji 包）"""

    def __init__(self):
        # 直接导入，如果失败说明环境配置有问题，应该立即报错（Fail Fast）
        import emoji
        self.emoji = emoji

    def __call__(self, text: TextData) -> TextData:
        return TextData(content=self.emoji.emojize(f":star: {text.content} :star:"))
