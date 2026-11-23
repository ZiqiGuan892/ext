#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
文件名: fix_matplotlib_chinese_font.py
作者: Weiyue Sun
邮箱: sunweiyue@modelbest.cn
创建日期: 2025-07-19
创建时间: 16:13:28
修改日期: 2025-07-21
描述: matplotlib 中文字体修复模块，解决中文显示为方块的问题。

功能特点：
- 自动检测系统已安装的中文字体
- 如无可用中文字体，自动从多个源下载高质量中文字体（Noto Sans CJK、思源黑体、文泉驿微米黑）
- 智能缓存机制，避免重复下载
- 支持多种字体格式（.ttf, .ttc）
- 自动重建matplotlib字体缓存
- 支持通过环境变量自定义字体缓存目录

使用方法：
    在你的绘图脚本开头添加：

    from modelbest_audio_dataset.utils.fix_matplotlib_chinese_font import fix_matplotlib_chinese_font
    fix_matplotlib_chinese_font()

然后正常使用 matplotlib，中文就能正确显示了。

环境变量配置：
    可以通过环境变量 MODELBEST_FONT_CACHE_DIR 自定义字体缓存目录
    
    # 设置自定义缓存目录（可选）
    export MODELBEST_FONT_CACHE_DIR="/your/custom/font/cache/dir"
    
    # 如果不设置，默认使用：~/.cache/modelbest/fonts (在 Windows 上为 %USERPROFILE%/.cache/modelbest/fonts)

支持的字体：
- Google Noto Sans CJK (首选) - 19MB，全面支持中日韩文字
- Adobe Source Han Sans (思源黑体) - 备选方案
- 文泉驿微米黑 - 轻量级开源字体

Copyright (c) 2025 Weiyue Sun
"""
from __future__ import annotations

import os
import urllib.request
import warnings
from pathlib import Path
from typing import List, TypedDict

import matplotlib
import matplotlib.pyplot as plt
import matplotlib.font_manager as fm


def find_system_chinese_font() -> str | None:
    """
    在系统中查找已安装的可用的中文字体。
    会扫描matplotlib的字体列表和一些常见路径。

    返回:
        str: 找到的中文字体文件路径，如果没找到返回 None
    """
    # 1. 从 matplotlib 的字体列表中查找
    font_keywords = [
        'SimHei', 'Microsoft YaHei', 'PingFang SC', 'STHeiti', 'WenQuanYi', 'wqy',
        'Source Han Sans', 'Noto Sans CJK', 'Droid Sans Fallback'
    ]
    for font in fm.fontManager.ttflist:
        if font.name is None:
            continue
        for keyword in font_keywords:
            if keyword.lower() in font.name.lower():
                # 确认字体文件真实存在
                if os.path.exists(font.fname):
                    print(
                        f"fix_matplotlib_chinese_font: 发现已安装中文字体 '{font.name}' at {font.fname}")
                    return font.fname

    # 2. 检查一些常见路径 (作为后备)
    font_paths = [
        # Linux
        '/usr/share/fonts/truetype/wqy/wqy-microhei.ttc',
        '/usr/share/fonts/truetype/wqy/wqy-zenhei.ttc',
        # macOS
        '/System/Library/Fonts/PingFang.ttc',
        '/System/Library/Fonts/Supplemental/PingFang.ttc',
        '/System/Library/Fonts/STHeiti Light.ttc',
        # Windows
        'C:/Windows/Fonts/msyh.ttc',
        'C:/Windows/Fonts/simhei.ttf',
    ]
    for path in font_paths:
        if os.path.exists(path):
            print(f"fix_matplotlib_chinese_font: 发现预设路径字体 at {path}")
            return path

    return None


class FontOption(TypedDict):
    name: str
    urls: List[str]
    is_archive: bool
    archive_path: str | None


def download_and_cache_font() -> str | None:
    """
    下载并缓存一个中文字体。
    会依次尝试多个下载源，包括文泉驿微米黑和Noto Sans CJK。

    返回:
        str: 缓存的字体文件路径，如果下载失败返回 None
    """
    # 定义多个字体选项和对应的下载源
    font_options: List[FontOption] = [
        {
            "name": "NotoSansCJK-Regular.ttc",
            "urls": [
                "https://raw.githubusercontent.com/googlefonts/noto-cjk/main/Sans/OTC/NotoSansCJK-Regular.ttc",
                "https://github.com/googlefonts/noto-cjk/raw/main/Sans/OTC/NotoSansCJK-Regular.ttc"
            ],
            "is_archive": False,
            "archive_path": None
        },
        {
            "name": "SourceHanSans-Regular.ttc",
            "urls": [
                "https://raw.githubusercontent.com/adobe-fonts/source-han-sans/release/OTC/SourceHanSans-Regular.ttc",
                "https://github.com/adobe-fonts/source-han-sans/raw/release/OTC/SourceHanSans-Regular.ttc"
            ],
            "is_archive": False,
            "archive_path": None
        },
        {
            "name": "WenQuanYiMicroHei.ttf",
            "urls": [
                "https://raw.githubusercontent.com/Haitang-Project/wqy-micro-hei-fonts/master/WenQuanYiMicroHei.ttf",
                "https://gitee.com/mirrors/wqy-micro-hei/raw/master/WenQuanYiMicroHei.ttf"
            ],
            "is_archive": False,
            "archive_path": None
        }
    ]

    # 从环境变量获取字体缓存目录，如果未设置，则使用用户主目录下的 .cache/modelbest/fonts
    default_cache_dir = Path.home() / ".cache" / "modelbest" / "fonts"
    cache_dir_str = os.environ.get(
        "MODELBEST_FONT_CACHE_DIR", str(default_cache_dir))
    cache_dir = Path(cache_dir_str)
    cache_dir.mkdir(parents=True, exist_ok=True)

    # 先检查是否已经有缓存的字体
    font_option: FontOption
    for font_option in font_options:
        font_cache_path = cache_dir / font_option["name"]
        if font_cache_path.exists() and font_cache_path.stat().st_size > 10000:
            print(
                f"fix_matplotlib_chinese_font: 发现缓存字体 {font_option['name']} at {font_cache_path}")
            return str(font_cache_path)

    # 尝试下载字体
    for font_option in font_options:
        font_name = font_option["name"]
        font_cache_path = cache_dir / font_name

        print(f"fix_matplotlib_chinese_font: 尝试下载字体 {font_name}...")

        font_url: str
        for i, font_url in enumerate(font_option["urls"]):
            print(
                f"fix_matplotlib_chinese_font: 正在尝试从源 {i+1} ({font_url}) 下载...")

            try:
                req = urllib.request.Request(
                    font_url, headers={'User-Agent': 'Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36'})

                # 直接下载字体文件
                with urllib.request.urlopen(req, timeout=30) as response, open(font_cache_path, 'wb') as out_file:
                    out_file.write(response.read())

                # 验证下载的文件
                if font_cache_path.exists() and font_cache_path.stat().st_size > 10000:
                    print(f"fix_matplotlib_chinese_font: 字体 {font_name} 下载完成。")
                    return str(font_cache_path)
                else:
                    warnings.warn(f"从 {font_url} 下载的字体文件似乎已损坏或为空。")
                    if font_cache_path.exists():
                        os.remove(font_cache_path)

            except Exception as e:
                warnings.warn(f"从源 {i+1} ({font_url}) 下载字体失败: {e}")
                if font_cache_path.exists():
                    os.remove(font_cache_path)
                continue

    warnings.warn("fix_matplotlib_chinese_font: 尝试所有字体下载源均失败。")
    return None


def get_chinese_font_properties() -> fm.FontProperties | None:
    """
    查找、下载并返回一个可用于 matplotlib 的中文字体属性对象。

    此函数会按以下顺序查找字体：
    1. 在 matplotlib 的已知字体列表中搜索。
    2. 检查操作系统预设的常见字体路径。
    3. 如果都找不到，则尝试从网络下载并缓存字体。

    返回:
        fm.FontProperties | None: 如果成功找到或下载字体，则返回一个
                                  可以直接传递给 matplotlib 函数 `fontproperties`
                                  参数的对象。如果所有尝试都失败，则返回 None。
    """
    font_path = find_system_chinese_font()

    if font_path is None:
        warnings.warn("fix_matplotlib_chinese_font: 未找到系统本地中文字体，尝试下载...")
        font_path = download_and_cache_font()
        if font_path:
            warnings.warn(
                "fix_matplotlib_chinese_font: 重建matplotlib字体缓存，这可能需要一些时间...")
            try:
                # 只是为了触发可能的缓存重建，但主要依赖路径
                fm.fontManager.addfont(font_path)
                fm.fontManager = fm.FontManager()
                warnings.warn("fix_matplotlib_chinese_font: 字体缓存重建完成。")
            except Exception as e:
                warnings.warn(
                    f"自动重建字体缓存失败: {e}。可能需要手动删除缓存文件 '{matplotlib.get_cachedir()}' 或重启Python环境。")

    if font_path is None:
        warnings.warn("fix_matplotlib_chinese_font: 失败, 未找到或成功下载中文字体文件。")
        return None

    try:
        font_prop = fm.FontProperties(fname=font_path)
        font_name = font_prop.get_name()
        print(
            f"fix_matplotlib_chinese_font: 成功, 将使用字体: {font_name} (来自: {os.path.basename(font_path)})")

        # 仍然设置全局参数作为一种“尽力而为”的后备方案
        plt.rcParams['axes.unicode_minus'] = False

        return font_prop
    except Exception as e:
        warnings.warn(
            f"fix_matplotlib_chinese_font: 失败, 处理字体文件 {font_path} 时出错: {e}")
        return None


def test_chinese() -> None:
    """验证中文字体是否正常显示"""
    print("=== matplotlib 中文字体配置测试 ===")
    font_prop = get_chinese_font_properties()

    if font_prop is None:
        print("获取中文字体失败，无法进行测试。")
        return

    plt.plot([1, 2, 3], [1, 4, 2], label='数据线')
    plt.title('中文标题', fontproperties=font_prop)
    plt.xlabel('横轴', fontproperties=font_prop)
    plt.ylabel('纵轴', fontproperties=font_prop)
    plt.legend(prop=font_prop)  # 图例
    plt.text(2, 3, '中文注释', ha='center', fontproperties=font_prop)  # 注释
    plt.savefig('chinese_test.png')
    print("✓ 测试完成，图片已保存")


if __name__ == "__main__":
    test_chinese()
