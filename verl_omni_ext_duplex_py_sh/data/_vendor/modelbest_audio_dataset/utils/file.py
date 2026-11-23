from __future__ import annotations
import os
from typing import Dict, Tuple


def count_files_and_subfiles(folder_path: str, depth: int = 0, max_depth: int = 2) -> Tuple[int, Dict[str, Tuple[int, dict]]]:
    """统计文件夹中的文件总数，支持层级限制和树状结构显示"""
    if depth > max_depth:
        return 0, {}

    file_count = 0
    folder_data: Dict[str, Tuple[int, dict]] = {}

    try:
        # 获取文件和子文件夹
        with os.scandir(folder_path) as entries:
            for entry in entries:
                if entry.is_file():
                    file_count += 1
                elif entry.is_dir():
                    # 递归统计子文件夹中的文件数
                    subfolder_count, subfolder_data = count_files_and_subfiles(
                        entry.path, depth + 1, max_depth)
                    folder_data[entry.name] = (subfolder_count, subfolder_data)
                    file_count += subfolder_count
    except PermissionError:
        print(f"权限不足，无法访问：{folder_path}")

    return file_count, folder_data


def display_tree(folder_name: str, folder_data: Dict[str, Tuple[int, dict]], file_count: int, depth: int = 0) -> None:
    """以树状结构显示文件夹统计结果"""
    indent = "  " * depth
    print(f"{indent}- {folder_name}: {file_count} files")

    for subfolder, (subfolder_count, subfolder_data) in folder_data.items():
        display_tree(subfolder, subfolder_data, subfolder_count, depth + 1)


if __name__ == "__main__":
    # 示例路径：替换为你要统计的文件夹路径

    root_folder = "output_annotation"

    # 开始统计
    print("文件夹文件统计：")
    total_count, folder_structure = count_files_and_subfiles(root_folder)
    display_tree(os.path.basename(root_folder), folder_structure, total_count)
    print(f"总文件数: {total_count}")
