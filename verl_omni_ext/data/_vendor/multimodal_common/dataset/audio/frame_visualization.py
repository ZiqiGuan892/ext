"""
帧可视化工具：用于可视化处理后的帧数据、位置对应关系和 raw_data

主要功能：
1. 保存处理后的帧图像（包括原图和 slice patches）
2. 显示每帧在 input_ids 中的位置（通过 image_bound）
3. 展示 raw_data 和帧的对应关系
4. 生成 HTML 可视化报告

使用方式：
    from frame_visualization import FrameVisualizer
    
    visualizer = FrameVisualizer(output_dir="/path/to/output")
    visualizer.save_visualization(res_data, sample_id="sample_001")
"""
from __future__ import annotations

import os
import json
import base64
import hashlib
from io import BytesIO
from pathlib import Path
from typing import Dict, Any, List, Optional, Tuple, Union
from datetime import datetime
import torch
import numpy as np
from PIL import Image


def compress_repeated_tokens(text: str) -> str:
    """
    压缩重复的 token，如 <unk><unk><unk> 变成 <unk*3>
    
    Args:
        text: 原始文本
        
    Returns:
        压缩后的文本
    """
    import re
    
    # 压缩 <unk> 重复
    def replace_unk(match):
        count = len(match.group(0)) // len('<unk>')
        return f'<unk*{count}>'
    text = re.sub(r'(<unk>){2,}', replace_unk, text)
    
    # 压缩 <|audio|> 重复
    def replace_audio(match):
        count = len(match.group(0)) // len('<|audio|>')
        return f'<|audio|*{count}>'
    text = re.sub(r'(<\|audio\|>){2,}', replace_audio, text)
    
    return text


def split_by_units(text: str) -> list:
    """
    按 <unit>...</unit> 分割文本
    
    Args:
        text: 原始文本
        
    Returns:
        [(prefix, unit_content), ...] 列表，prefix 是 unit 之前的内容
    """
    import re
    
    units = []
    # 匹配 <unit>...</unit> 或 </unit><unit>
    pattern = r'<unit>(.*?)</unit>'
    
    last_end = 0
    for match in re.finditer(pattern, text, re.DOTALL):
        prefix = text[last_end:match.start()]
        unit_content = match.group(1)
        units.append({
            'prefix': prefix,
            'content': unit_content,
            'full': match.group(0),
            'start': match.start(),
            'end': match.end(),
        })
        last_end = match.end()
    
    # 添加最后的尾部
    if last_end < len(text):
        suffix = text[last_end:]
        if suffix.strip():
            units.append({
                'prefix': suffix,
                'content': '',
                'full': '',
                'start': last_end,
                'end': len(text),
            })
    
    return units


def sanitize_sample_id(sample_id: str, max_length: int = 100) -> str:
    """
    处理 sample_id，确保不会因为太长而导致文件名错误
    
    Args:
        sample_id: 原始 sample_id
        max_length: 最大长度（默认 100）
        
    Returns:
        处理后的安全 sample_id
    """
    if sample_id is None:
        return datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    
    # 替换不安全的字符
    safe_id = sample_id.replace('/', '_').replace('\\', '_').replace(':', '_')
    safe_id = safe_id.replace('<', '(').replace('>', ')').replace('|', '_')
    safe_id = safe_id.replace('"', "'").replace('?', '_').replace('*', '_')
    
    # 如果长度超限，截断并添加 hash
    if len(safe_id) > max_length:
        # 计算原始 sample_id 的 hash
        hash_suffix = hashlib.md5(sample_id.encode()).hexdigest()[:8]
        # 截断前面部分，保留 hash
        truncated = safe_id[:max_length - 9]  # 9 = 1 (下划线) + 8 (hash)
        safe_id = f"{truncated}_{hash_suffix}"
    
    return safe_id


def tensor_to_pil(tensor: torch.Tensor) -> Image.Image:
    """
    将 tensor 转换为 PIL Image
    
    Args:
        tensor: 图像 tensor，shape 为 (C, H, W) 或 (H, W, C)
        
    Returns:
        PIL Image
    """
    if tensor is None:
        return None
    
    # 转换为 numpy
    if isinstance(tensor, torch.Tensor):
        img_np = tensor.detach().cpu().numpy()
    else:
        img_np = np.array(tensor)
    
    # 处理不同的 shape
    if len(img_np.shape) == 3:
        if img_np.shape[0] in [1, 3, 4]:  # (C, H, W)
            img_np = np.transpose(img_np, (1, 2, 0))
    
    # 归一化到 0-255
    if img_np.max() <= 1.0:
        img_np = (img_np * 255).astype(np.uint8)
    else:
        img_np = img_np.astype(np.uint8)
    
    # 处理单通道
    if len(img_np.shape) == 2:
        return Image.fromarray(img_np, mode='L')
    elif img_np.shape[2] == 1:
        return Image.fromarray(img_np[:, :, 0], mode='L')
    elif img_np.shape[2] == 3:
        return Image.fromarray(img_np, mode='RGB')
    elif img_np.shape[2] == 4:
        return Image.fromarray(img_np, mode='RGBA')
    else:
        raise ValueError(f"Unsupported image shape: {img_np.shape}")


def pil_to_base64(img: Image.Image, format: str = "PNG") -> str:
    """
    将 PIL Image 转换为 base64 字符串
    
    Args:
        img: PIL Image
        format: 图像格式
        
    Returns:
        base64 编码的字符串
    """
    if img is None:
        return ""
    
    buffer = BytesIO()
    img.save(buffer, format=format)
    return base64.b64encode(buffer.getvalue()).decode('utf-8')


def decode_input_ids(input_ids: torch.Tensor, tokenizer) -> str:
    """
    将 input_ids 解码为文本
    
    Args:
        input_ids: token ids tensor
        tokenizer: tokenizer 对象
        
    Returns:
        解码后的文本
    """
    if input_ids is None:
        return ""
    
    if isinstance(input_ids, torch.Tensor):
        ids = input_ids.squeeze().tolist()
    else:
        ids = list(input_ids)
    
    try:
        return tokenizer.decode(ids, skip_special_tokens=False)
    except:
        return f"[ids: {len(ids)} tokens]"


def extract_image_positions(image_bound: torch.Tensor) -> List[Tuple[int, int]]:
    """
    从 image_bound 提取每个图像的位置范围
    
    Args:
        image_bound: 图像边界 tensor，shape 为 (num_images, 2)
        
    Returns:
        位置列表 [(start, end), ...]
    """
    if image_bound is None:
        return []
    
    if isinstance(image_bound, torch.Tensor):
        bounds = image_bound.detach().cpu().numpy()
    else:
        bounds = np.array(image_bound)
    
    if len(bounds.shape) == 1:
        bounds = bounds.reshape(-1, 2)
    
    return [(int(b[0]), int(b[1])) for b in bounds]


class FrameVisualizer:
    """
    帧可视化器
    
    用于保存和展示处理后的帧数据、位置对应关系和 raw_data
    """
    
    def __init__(self, output_dir: str, tokenizer=None):
        """
        初始化可视化器
        
        Args:
            output_dir: 输出目录
            tokenizer: tokenizer 对象（可选，用于解码 input_ids）
        """
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.tokenizer = tokenizer
    
    def save_visualization(
        self,
        res_data: Dict[str, Any],
        sample_id: str = None,
        save_images: bool = True,
        save_html: bool = True,
        save_json: bool = True,
        stats: Dict[str, Any] = None,
    ) -> str:
        """
        保存可视化结果
        
        Args:
            res_data: 从 _build_item_impl 返回的数据字典
            sample_id: 样本 ID（用于命名文件）
            save_images: 是否保存图像文件
            save_html: 是否生成 HTML 报告
            save_json: 是否保存 JSON 元数据
            stats: 统计信息字典，包含帧数、slice数等
            
        Returns:
            输出目录路径
        """
        # 处理 sample_id，确保文件名安全且不会过长
        original_sample_id = sample_id
        sample_id = sanitize_sample_id(sample_id)
        
        sample_dir = self.output_dir / sample_id
        sample_dir.mkdir(parents=True, exist_ok=True)
        
        # 提取数据
        input_ids = res_data.get('input_ids')
        raw_data = res_data.get('raw_data', '')
        image_list = res_data.get('image_list', [])
        image_bound = res_data.get('image_bound')
        pixel_values = res_data.get('pixel_values', [])
        tgt_sizes = res_data.get('tgt_sizes', [])
        
        # 提取图像位置
        image_positions = extract_image_positions(image_bound)
        
        # 保存图像
        image_info_list = []
        if save_images and image_list:
            images_dir = sample_dir / "images"
            images_dir.mkdir(exist_ok=True)
            
            for i, img in enumerate(image_list):
                try:
                    if isinstance(img, Image.Image):
                        pil_img = img
                    elif isinstance(img, (torch.Tensor, np.ndarray)):
                        pil_img = tensor_to_pil(img)
                    else:
                        pil_img = None
                    
                    if pil_img:
                        img_path = images_dir / f"frame_{i:04d}.png"
                        pil_img.save(img_path)
                        
                        # 获取该图像在 input_ids 中的位置
                        pos = image_positions[i] if i < len(image_positions) else None
                        
                        image_info_list.append({
                            'index': i,
                            'path': str(img_path.relative_to(sample_dir)),
                            'size': pil_img.size,
                            'position': pos,
                            'base64': pil_to_base64(pil_img) if save_html else None,
                        })
                except Exception as e:
                    image_info_list.append({
                        'index': i,
                        'error': str(e),
                    })
        
        # 构建元数据
        metadata = {
            'sample_id': sample_id,
            'original_sample_id': original_sample_id,  # 保存原始的 sample_id 用于追溯
            'timestamp': datetime.now().isoformat(),
            'raw_data': raw_data,
            'input_ids_length': input_ids.shape[-1] if input_ids is not None else 0,
            'num_images': len(image_list),
            'image_positions': image_positions,
            'tgt_sizes': tgt_sizes if isinstance(tgt_sizes, list) else tgt_sizes.tolist() if hasattr(tgt_sizes, 'tolist') else [],
            'images': [{k: v for k, v in info.items() if k != 'base64'} for info in image_info_list],
            'stats': stats or {},  # 统计信息
        }
        
        # 保存 JSON
        if save_json:
            json_path = sample_dir / "metadata.json"
            with open(json_path, 'w', encoding='utf-8') as f:
                json.dump(metadata, f, ensure_ascii=False, indent=2)
        
        # 生成 HTML
        if save_html:
            html_path = sample_dir / "visualization.html"
            html_content = self._generate_html(metadata, image_info_list, raw_data)
            with open(html_path, 'w', encoding='utf-8') as f:
                f.write(html_content)
        
        return str(sample_dir)
    
    def _generate_stats_html(self, stats: Dict[str, Any]) -> str:
        """
        生成统计信息的 HTML
        
        Args:
            stats: 统计信息字典
            
        Returns:
            HTML 字符串
        """
        if not stats:
            return ''
        
        items = []
        # 定义要显示的统计项及其标签
        stat_labels = {
            'num_frames': '帧数',
            'num_hd_slices': 'HD Slice 数',
            'hd_slice_frames': 'HD 帧数',
            'fps': 'FPS',
            'step_sec': 'Step Sec',
            'video_duration': '视频时长 (s)',
            'is_duplex': '是否双工',
            'hd_slice_enabled': 'HD Slice 启用',
        }
        
        for key, label in stat_labels.items():
            if key in stats:
                value = stats[key]
                if isinstance(value, bool):
                    value = '是' if value else '否'
                elif isinstance(value, float):
                    value = f'{value:.2f}'
                items.append(f'''
                <div class="meta-item">
                    <div class="label">{label}</div>
                    <div class="value">{value}</div>
                </div>
                ''')
        
        # 添加其他未定义标签的统计项
        for key, value in stats.items():
            if key not in stat_labels:
                if isinstance(value, bool):
                    value = '是' if value else '否'
                elif isinstance(value, float):
                    value = f'{value:.2f}'
                items.append(f'''
                <div class="meta-item">
                    <div class="label">{key}</div>
                    <div class="value">{value}</div>
                </div>
                ''')
        
        return ''.join(items)
    
    def _generate_html(
        self,
        metadata: Dict[str, Any],
        image_info_list: List[Dict[str, Any]],
        raw_data: str,
    ) -> str:
        """
        生成 HTML 可视化报告
        
        Args:
            metadata: 元数据字典
            image_info_list: 图像信息列表
            raw_data: 原始消息文本
            
        Returns:
            HTML 字符串
        """
        # 压缩重复 token 并处理特殊字符
        raw_data_compressed = compress_repeated_tokens(raw_data)
        raw_data_escaped = (
            raw_data_compressed
            .replace('&', '&amp;')
            .replace('<', '&lt;')
            .replace('>', '&gt;')
            .replace('\n', '<br>')
        )
        
        # 按 unit 分割
        units = split_by_units(raw_data_compressed)
        units_html = []
        for i, unit in enumerate(units):
            unit_content_escaped = (
                unit['content']
                .replace('&', '&amp;')
                .replace('<', '&lt;')
                .replace('>', '&gt;')
            )
            prefix_escaped = (
                unit['prefix']
                .replace('&', '&amp;')
                .replace('<', '&lt;')
                .replace('>', '&gt;')
            ) if unit['prefix'] else ''
            
            # 判断是否包含 speak 或 listen
            has_speak = '<|speak|>' in unit['content']
            has_listen = '<|listen|>' in unit['content']
            unit_type = 'speak' if has_speak else ('listen' if has_listen else 'other')
            type_class = f'unit-{unit_type}'
            
            units_html.append(f'''
            <div class="unit-card {type_class}">
                <div class="unit-header">Unit {i} <span class="unit-type">[{unit_type.upper()}]</span></div>
                <div class="unit-content">{unit_content_escaped if unit_content_escaped else prefix_escaped}</div>
            </div>
            ''')
        
        # 生成图像网格 HTML
        images_html = []
        for info in image_info_list:
            if 'error' in info:
                images_html.append(f'''
                <div class="image-card error">
                    <div class="image-header">Frame {info['index']}</div>
                    <div class="error-msg">Error: {info['error']}</div>
                </div>
                ''')
            elif info.get('base64'):
                pos_str = f"Position: [{info['position'][0]}, {info['position'][1]}]" if info.get('position') else "Position: N/A"
                size_str = f"Size: {info['size'][0]}x{info['size'][1]}" if info.get('size') else ""
                images_html.append(f'''
                <div class="image-card">
                    <div class="image-header">Frame {info['index']}</div>
                    <img src="data:image/png;base64,{info['base64']}" alt="Frame {info['index']}">
                    <div class="image-info">
                        <div>{pos_str}</div>
                        <div>{size_str}</div>
                    </div>
                </div>
                ''')
        
        # 生成位置映射表
        position_rows = []
        for i, pos in enumerate(metadata.get('image_positions', [])):
            if pos:
                position_rows.append(f'''
                <tr>
                    <td>{i}</td>
                    <td>{pos[0]}</td>
                    <td>{pos[1]}</td>
                    <td>{pos[1] - pos[0]}</td>
                </tr>
                ''')
        
        html = f'''<!DOCTYPE html>
<html lang="zh-CN">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>Frame Visualization - {metadata['sample_id']}</title>
    <style>
        * {{
            box-sizing: border-box;
            margin: 0;
            padding: 0;
        }}
        body {{
            font-family: -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, 'Helvetica Neue', Arial, sans-serif;
            background: #f5f5f5;
            padding: 20px;
            line-height: 1.6;
        }}
        .container {{
            max-width: 1400px;
            margin: 0 auto;
        }}
        h1, h2, h3 {{
            color: #333;
            margin-bottom: 15px;
        }}
        h1 {{
            border-bottom: 2px solid #007bff;
            padding-bottom: 10px;
        }}
        .section {{
            background: white;
            border-radius: 8px;
            padding: 20px;
            margin-bottom: 20px;
            box-shadow: 0 2px 4px rgba(0,0,0,0.1);
        }}
        .meta-grid {{
            display: grid;
            grid-template-columns: repeat(auto-fill, minmax(200px, 1fr));
            gap: 15px;
        }}
        .meta-item {{
            background: #f8f9fa;
            padding: 10px 15px;
            border-radius: 4px;
        }}
        .meta-item .label {{
            font-size: 12px;
            color: #666;
            text-transform: uppercase;
        }}
        .meta-item .value {{
            font-size: 18px;
            font-weight: bold;
            color: #333;
        }}
        .raw-data {{
            background: #1e1e1e;
            color: #d4d4d4;
            padding: 15px;
            border-radius: 4px;
            font-family: 'Consolas', 'Monaco', monospace;
            font-size: 13px;
            overflow-x: auto;
            white-space: pre-wrap;
            word-break: break-all;
            max-height: 400px;
            overflow-y: auto;
        }}
        .image-grid {{
            display: grid;
            grid-template-columns: repeat(auto-fill, minmax(200px, 1fr));
            gap: 15px;
        }}
        .image-card {{
            background: #fff;
            border: 1px solid #ddd;
            border-radius: 8px;
            overflow: hidden;
            transition: transform 0.2s, box-shadow 0.2s;
        }}
        .image-card:hover {{
            transform: translateY(-2px);
            box-shadow: 0 4px 12px rgba(0,0,0,0.15);
        }}
        .image-card.error {{
            border-color: #dc3545;
            background: #fff5f5;
        }}
        .image-header {{
            background: #007bff;
            color: white;
            padding: 8px 12px;
            font-weight: bold;
            font-size: 14px;
        }}
        .image-card.error .image-header {{
            background: #dc3545;
        }}
        .image-card img {{
            width: 100%;
            height: auto;
            display: block;
        }}
        .image-info {{
            padding: 10px 12px;
            font-size: 12px;
            color: #666;
            background: #f8f9fa;
        }}
        .error-msg {{
            padding: 15px;
            color: #dc3545;
        }}
        table {{
            width: 100%;
            border-collapse: collapse;
            margin-top: 10px;
        }}
        th, td {{
            border: 1px solid #ddd;
            padding: 10px 12px;
            text-align: left;
        }}
        th {{
            background: #007bff;
            color: white;
        }}
        tr:nth-child(even) {{
            background: #f8f9fa;
        }}
        tr:hover {{
            background: #e9ecef;
        }}
        .highlight {{
            background: #fff3cd;
            padding: 2px 4px;
            border-radius: 2px;
        }}
        .units-grid {{
            display: flex;
            flex-direction: column;
            gap: 10px;
        }}
        .unit-card {{
            background: #fff;
            border: 1px solid #ddd;
            border-radius: 6px;
            overflow: hidden;
        }}
        .unit-card.unit-speak {{
            border-left: 4px solid #28a745;
        }}
        .unit-card.unit-listen {{
            border-left: 4px solid #6c757d;
        }}
        .unit-card.unit-other {{
            border-left: 4px solid #ffc107;
        }}
        .unit-header {{
            background: #f8f9fa;
            padding: 8px 12px;
            font-weight: bold;
            font-size: 13px;
            border-bottom: 1px solid #eee;
        }}
        .unit-type {{
            font-weight: normal;
            font-size: 11px;
            color: #666;
            margin-left: 8px;
        }}
        .unit-card.unit-speak .unit-type {{
            color: #28a745;
        }}
        .unit-card.unit-listen .unit-type {{
            color: #6c757d;
        }}
        .unit-content {{
            padding: 10px 12px;
            font-family: 'Consolas', 'Monaco', monospace;
            font-size: 12px;
            color: #333;
            word-break: break-all;
            white-space: pre-wrap;
        }}
    </style>
</head>
<body>
    <div class="container">
        <h1>Frame Visualization Report</h1>
        
        <div class="section">
            <h2>Overview</h2>
            <div class="meta-grid">
                <div class="meta-item">
                    <div class="label">Sample ID</div>
                    <div class="value">{metadata['sample_id']}</div>
                </div>
                <div class="meta-item">
                    <div class="label">Timestamp</div>
                    <div class="value">{metadata['timestamp'][:19]}</div>
                </div>
                <div class="meta-item">
                    <div class="label">Input IDs Length</div>
                    <div class="value">{metadata['input_ids_length']}</div>
                </div>
                <div class="meta-item">
                    <div class="label">Number of Images</div>
                    <div class="value">{metadata['num_images']}</div>
                </div>
                {self._generate_stats_html(metadata.get('stats', {}))}
            </div>
        </div>
        
        <div class="section">
            <h2>Raw Data (Compressed)</h2>
            <div class="raw-data">{raw_data_escaped}</div>
        </div>
        
        <div class="section">
            <h2>Units ({len(units)})</h2>
            <p>每个 unit 独立可视化，绿色=SPEAK，灰色=LISTEN</p>
            <div class="units-grid">
                {''.join(units_html) if units_html else '<p>No units found</p>'}
            </div>
        </div>
        
        <div class="section">
            <h2>Image Position Mapping</h2>
            <p>每个图像在 input_ids 中的位置范围</p>
            <table>
                <thead>
                    <tr>
                        <th>Frame Index</th>
                        <th>Start Position</th>
                        <th>End Position</th>
                        <th>Token Count</th>
                    </tr>
                </thead>
                <tbody>
                    {''.join(position_rows) if position_rows else '<tr><td colspan="4">No position data</td></tr>'}
                </tbody>
            </table>
        </div>
        
        <div class="section">
            <h2>Processed Frames ({len(image_info_list)})</h2>
            <div class="image-grid">
                {''.join(images_html) if images_html else '<p>No images</p>'}
            </div>
        </div>
    </div>
</body>
</html>'''
        
        return html


def save_frame_visualization(
    res_data: Dict[str, Any],
    output_dir: str,
    sample_id: str = None,
    tokenizer=None,
    stats: Dict[str, Any] = None,
) -> str:
    """
    便捷函数：保存帧可视化结果
    
    Args:
        res_data: 从 _build_item_impl 返回的数据字典
        output_dir: 输出目录
        sample_id: 样本 ID
        tokenizer: tokenizer 对象
        stats: 统计信息字典
        
    Returns:
        输出目录路径
    """
    visualizer = FrameVisualizer(output_dir, tokenizer)
    return visualizer.save_visualization(res_data, sample_id, stats=stats)


def visualize_frame_sequence(
    image_list: List[Any],
    image_bound: torch.Tensor,
    raw_data: str,
    output_path: str,
    title: str = "Frame Sequence",
) -> str:
    """
    可视化帧序列和位置对应关系
    
    Args:
        image_list: 图像列表
        image_bound: 图像边界 tensor
        raw_data: 原始消息文本
        output_path: 输出 HTML 文件路径
        title: 标题
        
    Returns:
        输出文件路径
    """
    # 提取位置
    positions = extract_image_positions(image_bound)
    
    # 处理图像
    image_data = []
    for i, img in enumerate(image_list):
        try:
            if isinstance(img, Image.Image):
                pil_img = img
            elif isinstance(img, (torch.Tensor, np.ndarray)):
                pil_img = tensor_to_pil(img)
            else:
                pil_img = None
            
            if pil_img:
                pos = positions[i] if i < len(positions) else None
                image_data.append({
                    'index': i,
                    'base64': pil_to_base64(pil_img),
                    'size': pil_img.size,
                    'position': pos,
                })
        except Exception as e:
            image_data.append({
                'index': i,
                'error': str(e),
            })
    
    # 生成简化版 HTML
    visualizer = FrameVisualizer(os.path.dirname(output_path) or '.')
    metadata = {
        'sample_id': title,
        'timestamp': datetime.now().isoformat(),
        'raw_data': raw_data,
        'input_ids_length': 0,
        'num_images': len(image_list),
        'image_positions': positions,
        'tgt_sizes': [],
        'images': image_data,
    }
    
    html_content = visualizer._generate_html(metadata, image_data, raw_data)
    
    with open(output_path, 'w', encoding='utf-8') as f:
        f.write(html_content)
    
    return output_path


# 环境变量控制的自动保存
DEBUG_SAVE_FRAMES = os.environ.get('DEBUG_SAVE_FRAMES', '0') == '1'
DEBUG_SAVE_FRAMES_PATH = os.environ.get('DEBUG_SAVE_FRAMES_PATH', '/tmp/frame_debug')


def maybe_save_frame_visualization(
    res_data: Dict[str, Any],
    sample_id: str = None,
    tokenizer=None,
    stats: Dict[str, Any] = None,
) -> Optional[str]:
    """
    根据环境变量决定是否保存帧可视化
    
    环境变量:
        DEBUG_SAVE_FRAMES: 设置为 '1' 启用
        DEBUG_SAVE_FRAMES_PATH: 输出目录路径
        
    Args:
        res_data: 从 _build_item_impl 返回的数据字典
        sample_id: 样本 ID
        tokenizer: tokenizer 对象
        stats: 统计信息字典
        
    Returns:
        输出目录路径（如果保存了），否则 None
    """
    if not DEBUG_SAVE_FRAMES:
        return None
    
    return save_frame_visualization(
        res_data,
        DEBUG_SAVE_FRAMES_PATH,
        sample_id,
        tokenizer,
        stats,
    )
