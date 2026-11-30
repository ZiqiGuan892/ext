#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
文件名: path_proxy.py
作者: Weiyue Sun
邮箱: sunweiyue@modelbest.cn
创建日期: 2024-06-25
创建时间: 05:29:00
描述: 提供一个可被继承的Path代理基类
"""
from __future__ import annotations

import os
from pathlib import Path
from typing import Union, Any, Iterator, List, Optional, BinaryIO, TextIO
import stat


class BasePathProxy:
    """
    一个基础的Path代理类。

    它通过组合包装了一个底层的`pathlib.Path`对象，并使用`__getattr__`
    将所有未在本类中定义的方法和属性的调用"动态转发"到底层的`Path`对象。

    同时显式实现了Path的所有主要方法，提供完整的静态分析支持。
    """

    def __init__(self, path: Union[str, Path, 'BasePathProxy']):
        if isinstance(path, BasePathProxy):
            self._path = path._path
        else:
            self._path = Path(path)

    def __getattr__(self, name: str) -> Any:
        # 将所有其他属性和方法的访问代理给底层的Path对象
        return getattr(self._path, name)

    def __str__(self) -> str:
        return str(self._path)

    def __fspath__(self) -> str:
        # 允许对象在os.path函数等需要类路径对象（os.PathLike）的地方使用
        return str(self._path)

    def __truediv__(self, other: Union[str, Path]) -> Path:
        # 使 / 运算符能够工作并返回一个普通的Path对象
        return self._path / other

    def __rtruediv__(self, other: Union[str, Path]) -> Path:
        return Path(other) / self._path

    # === Path的主要属性 ===
    @property
    def parts(self) -> tuple:
        """路径的各个组成部分"""
        return self._path.parts

    @property
    def parent(self) -> Path:
        """父目录"""
        return self._path.parent

    @property
    def parents(self) -> List[Path]:
        """所有父目录"""
        return self._path.parents

    @property
    def name(self) -> str:
        """文件名（包含扩展名）"""
        return self._path.name

    @property
    def suffix(self) -> str:
        """文件扩展名"""
        return self._path.suffix

    @property
    def suffixes(self) -> List[str]:
        """所有文件扩展名"""
        return self._path.suffixes

    @property
    def stem(self) -> str:
        """文件名（不包含扩展名）"""
        return self._path.stem

    @property
    def anchor(self) -> str:
        """路径的锚点部分"""
        return self._path.anchor

    # === 路径操作方法 ===
    def joinpath(self, *args: Union[str, Path]) -> Path:
        """连接路径"""
        return self._path.joinpath(*args)

    def with_name(self, name: str) -> Path:
        """替换文件名"""
        return self._path.with_name(name)

    def with_suffix(self, suffix: str) -> Path:
        """替换文件扩展名"""
        return self._path.with_suffix(suffix)

    def with_stem(self, stem: str) -> Path:
        """替换文件名（不包含扩展名）"""
        return self._path.with_stem(stem)

    def relative_to(self, *other: Union[str, Path]) -> Path:
        """相对于另一个路径"""
        return self._path.relative_to(*other)

    def is_relative_to(self, *other: Union[str, Path]) -> bool:
        """检查是否相对于另一个路径"""
        return self._path.is_relative_to(*other)

    def as_posix(self) -> str:
        """返回POSIX风格的路径字符串"""
        return self._path.as_posix()

    def as_uri(self) -> str:
        """返回URI格式的路径"""
        return self._path.as_uri()

    def resolve(self, strict: bool = False) -> Path:
        """解析路径（绝对路径）"""
        return self._path.resolve(strict=strict)

    def absolute(self) -> Path:
        """返回绝对路径"""
        return self._path.absolute()

    def expanduser(self) -> Path:
        """展开用户目录"""
        return self._path.expanduser()

    # === 文件系统查询方法 ===
    def exists(self) -> bool:
        """检查路径是否存在"""
        return self._path.exists()

    def is_dir(self) -> bool:
        """检查是否为目录"""
        return self._path.is_dir()

    def is_file(self) -> bool:
        """检查是否为文件"""
        return self._path.is_file()

    def is_symlink(self) -> bool:
        """检查是否为符号链接"""
        return self._path.is_symlink()

    def is_socket(self) -> bool:
        """检查是否为socket"""
        return self._path.is_socket()

    def is_fifo(self) -> bool:
        """检查是否为FIFO"""
        return self._path.is_fifo()

    def is_block_device(self) -> bool:
        """检查是否为块设备"""
        return self._path.is_block_device()

    def is_char_device(self) -> bool:
        """检查是否为字符设备"""
        return self._path.is_char_device()

    def is_mount(self) -> bool:
        """检查是否为挂载点"""
        return self._path.is_mount()

    def samefile(self, other_path: Union[str, Path]) -> bool:
        """检查是否为同一个文件"""
        return self._path.samefile(other_path)

    # === 文件系统操作方法 ===
    def stat(self) -> os.stat_result:
        """获取文件状态"""
        return self._path.stat()

    def lstat(self) -> os.stat_result:
        """获取文件状态（不跟随符号链接）"""
        return self._path.lstat()

    def chmod(self, mode: int) -> None:
        """修改文件权限"""
        return self._path.chmod(mode)

    def mkdir(self, mode: int = 0o777, parents: bool = False, exist_ok: bool = False) -> None:
        """创建目录"""
        return self._path.mkdir(mode=mode, parents=parents, exist_ok=exist_ok)

    def rmdir(self) -> None:
        """删除目录"""
        return self._path.rmdir()

    def unlink(self, missing_ok: bool = False) -> None:
        """删除文件"""
        return self._path.unlink(missing_ok=missing_ok)

    def rename(self, target: Union[str, Path]) -> Path:
        """重命名文件"""
        return self._path.rename(target)

    def replace(self, target: Union[str, Path]) -> Path:
        """替换文件"""
        return self._path.replace(target)

    def symlink_to(self, target: Union[str, Path], target_is_directory: bool = False) -> None:
        """创建符号链接"""
        return self._path.symlink_to(target, target_is_directory=target_is_directory)

    def hardlink_to(self, target: Union[str, Path]) -> None:
        """创建硬链接"""
        return self._path.hardlink_to(target)

    def readlink(self) -> Path:
        """读取符号链接目标"""
        return self._path.readlink()

    def touch(self, mode: int = 0o666, exist_ok: bool = True) -> None:
        """创建文件或更新时间戳"""
        return self._path.touch(mode=mode, exist_ok=exist_ok)

    # === 目录遍历方法 ===
    def iterdir(self) -> Iterator[Path]:
        """遍历目录"""
        return self._path.iterdir()

    def glob(self, pattern: str) -> Iterator[Path]:
        """使用通配符匹配"""
        return self._path.glob(pattern)

    def rglob(self, pattern: str) -> Iterator[Path]:
        """递归使用通配符匹配"""
        return self._path.rglob(pattern)

    def walk(self, top_down: bool = True, on_error: Optional[callable] = None, follow_symlinks: bool = False):
        """遍历目录树"""
        return self._path.walk(top_down=top_down, on_error=on_error, follow_symlinks=follow_symlinks)

    # === 文件读写方法 ===
    def open(self, mode: str = 'r', buffering: int = -1, encoding: Optional[str] = None,
             errors: Optional[str] = None, newline: Optional[str] = None) -> Union[TextIO, BinaryIO]:
        """打开文件"""
        return self._path.open(mode=mode, buffering=buffering, encoding=encoding,
                               errors=errors, newline=newline)

    def read_bytes(self) -> bytes:
        """读取文件字节内容"""
        return self._path.read_bytes()

    def read_text(self, encoding: Optional[str] = None, errors: Optional[str] = None) -> str:
        """读取文件文本内容"""
        return self._path.read_text(encoding=encoding, errors=errors)

    def write_bytes(self, data: bytes) -> int:
        """写入字节到文件"""
        return self._path.write_bytes(data)

    def write_text(self, data: str, encoding: Optional[str] = None, errors: Optional[str] = None, newline: Optional[str] = None) -> int:
        """写入文本到文件"""
        return self._path.write_text(data, encoding=encoding, errors=errors, newline=newline)

    # === 比较和哈希方法 ===
    def __eq__(self, other: Any) -> bool:
        if isinstance(other, BasePathProxy):
            return self._path == other._path
        return self._path == other

    def __hash__(self) -> int:
        return hash(self._path)

    def __lt__(self, other: Union[Path, 'BasePathProxy']) -> bool:
        if isinstance(other, BasePathProxy):
            return self._path < other._path
        return self._path < other

    def __le__(self, other: Union[Path, 'BasePathProxy']) -> bool:
        if isinstance(other, BasePathProxy):
            return self._path <= other._path
        return self._path <= other

    def __gt__(self, other: Union[Path, 'BasePathProxy']) -> bool:
        if isinstance(other, BasePathProxy):
            return self._path > other._path
        return self._path > other

    def __ge__(self, other: Union[Path, 'BasePathProxy']) -> bool:
        if isinstance(other, BasePathProxy):
            return self._path >= other._path
        return self._path >= other
