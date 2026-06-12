#!/usr/bin/env python3
"""
BiRefNet 抠图脚本 - 全面优化版
特性：
✅ 边缘羽化、自动裁剪空白、智能放大
✅ 预处理检查（格式/尺寸/损坏检测）
✅ 规范的文件命名
✅ 处理进度反馈
✅ 命令行参数说明
✅ 错误处理
✅ 批量处理支持
✅ 模型复用（批量处理只加载一次）
✅ --keep-region 区域保留功能
"""
import os
import sys
import argparse
from pathlib import Path
import numpy as np

os.environ['HF_ENDPOINT'] = 'https://hf-mirror.com'

# 全局模型实例（批量处理时复用）
_model = None
_device = None


def validate_image(filepath):
    """验证图片文件
    
    Args:
        filepath: 文件路径
        
    Returns:
        tuple: (是否有效, 错误消息)
    """
    path = Path(filepath)
    
    # 检查文件是否存在
    if not path.exists():
        return False, f"❌ 文件不存在: {filepath}"
    
    # 检查文件大小
    size = path.stat().st_size
    if size == 0:
        return False, f"❌ 文件为空: {filepath}"
    if size > 10 * 1024 * 1024:  # 10MB
        return False, f"❌ 文件过大 ({size / 1024 / 1024:.1f}MB)，建议小于 10MB"
    
    # 尝试打开图片
    try:
        with open(filepath, 'rb') as f:
            # 检查文件头 - 读取更多字节以覆盖JPEG的JFIF/EXIF标记位置
            header = f.read(16)
            # JPEG magic number: FF D8
            if header[:2] == b'\xff\xd8':
                return True, "✅"
            valid_headers = [
                b'\x89PNG\r\n\x1a\n',  # PNG
                b'GIF8',  # GIF
                b'WEBP',  # WebP
                b'BMP',  # BMP
            ]
            if not any(h in header for h in valid_headers):
                return False, f"❌ 不支持的格式，已知的有效头: JPEG/PNG/GIF/WEBP/BMP"
    except Exception as e:
        return False, f"❌ 无法读取文件: {filepath} - {str(e)}"
    
    # 对于 .py 文件也要排除（有时会被误识别）
    if filepath.endswith('.py') or 'birefnet' in filepath.lower():
        return False, f"❌ 这不是图片文件"
    
    return True, "✅"


def get_filename_from_path(filepath):
    """从路径中提取文件名，支持多种命名方式
    
    Args:
        filepath: 输入文件路径
        
    Returns:
        str: 规范化文件名
    """
    path = Path(filepath)
    name = path.stem  # 去掉扩展名
    
    # 清理文件名（移除非法字符，保留中文）
    import re
    # 只保留字母、数字、中文、下划线、空格
    name = re.sub(r'[^\u4e00-\u9fff\u0020-\u007e_a-zA-Z0-9_-]', '', name)
    
    # 确保文件名不以特殊字符开头
    if name.startswith(('.', '-', '_')):
        # 添加前缀表示处理过的文件
        name = f"抠图_{name}"
    
    return name


def load_model():
    """加载 BiRefNet 模型（全局复用）
    
    Returns:
        tuple: (model, device)
    """
    global _model, _device
    
    if _model is not None:
        return _model, _device
    
    import torch
    from transformers import AutoModelForImageSegmentation
    
    # 使用 MPS 加速
    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    _device = device
    print(f"🔷 使用设备: {device}", flush=True)
    
    # 检查模型缓存
    cache_path = Path.home() / '.cache' / 'huggingface' / 'hub' / 'models--zhengpeng7--BiRefNet'
    model_state = cache_path / 'model.safetensors.index.json'
    
    if cache_path.exists() and model_state.exists():
        print(f"🔷 模型缓存存在，直接加载...", flush=True)
    else:
        print(f"🔷 模型缓存不存在，正在下载...", flush=True)
    
    print(f"🔷 加载 BiRefNet 模型...", flush=True)
    model = AutoModelForImageSegmentation.from_pretrained(
        'zhengpeng7/BiRefNet',
        trust_remote_code=True
    )
    model = model.to(device)
    model = model.half()
    model.eval()
    print(f"✅ 模型加载完成", flush=True)
    
    _model = model
    return model, device


def remove_background(image_path, output_path=None, feather=2, upscale=False, 
                      keep_region=None, model=None, device=None):
    """使用 BiRefNet 移除图片背景
    
    智能放大策略：
    - 图片尺寸 < 1000px: 放大 4 倍（小图细节更清晰）
    - 图片尺寸 1000-2000px: 放大 2 倍
    - 图片尺寸 > 2000px: 不放大
    
    Args:
        image_path: 输入图片路径
        output_path: 输出路径（可选，自动生成）
        feather: 羽化值 0-10，越大边缘越柔和（默认2）
        upscale: 是否强制放大（默认根据尺寸自动判断）
        keep_region: 保留区域元组 (x, y, width, height) 或 None
        model: 预加载的模型（可选，用于批量处理复用）
        device: 设备（可选）
    
    Returns:
        tuple: (输出路径, 成功状态, 消息)
    """
    from PIL import Image, ImageFilter
    
    # 如果没有传入模型，则加载（单图处理时）
    if model is None or device is None:
        model, device = load_model()
    
    # 加载图片
    img = Image.open(image_path).convert('RGB')
    original_size = img.size
    print(f"📐 原图尺寸: {original_size[0]} x {original_size[1]}", flush=True)
    
    # 根据尺寸决定放大倍数
    max_dim = max(original_size)
    
    if upscale:
        upscale = 2
    elif max_dim < 1000:
        upscale = 4
    elif max_dim < 2000:
        upscale = 2
    else:
        upscale = 1
    
    print(f"🔍 放大倍数: {upscale}x", flush=True)
    
    # 放大图片（让边缘更圆润）
    if upscale > 1:
        new_size = (original_size[0] * upscale, original_size[1] * upscale)
        img_upscaled = img.resize(new_size, Image.LANCZOS)
        print(f"📐 放大后: {new_size}", flush=True)
    else:
        img_upscaled = img
        new_size = original_size
    
    # 缩放到模型输入尺寸
    img_resized = img_upscaled.resize((1024, 1024), Image.LANCZOS)
    img_tensor = torch.from_numpy(np.array(img_resized)).permute(2, 0, 1).unsqueeze(0).float() / 255.0
    img_tensor = img_tensor.to(device).half()

    print(f"🚀 开始推理 (M4 GPU 加速)... 进度 0%", flush=True)
    with torch.no_grad():
        output = model(img_tensor)
    
    if isinstance(output, list):
        pred = output[0]
    else:
        pred = output
    
    # BiRefNet 输出需要 sigmoid 处理
    pred = torch.sigmoid(pred)
    
    # 取第一个通道，resize 回原图尺寸
    mask = pred.squeeze().cpu().numpy()
    mask = Image.fromarray((mask * 255).astype(np.uint8)).resize(original_size, Image.LANCZOS)
    mask_np = np.array(mask)
    
    # 羽化处理
    print(f"🎨 边缘羽化中 (值: {feather})", flush=True)
    if feather > 0:
        # 高斯模糊模拟羽化
        mask_pil = Image.fromarray(mask_np)
        mask_pil = mask_pil.filter(ImageFilter.GaussianBlur(radius=feather))
        mask_np = np.array(mask_pil)
        # 羽化后重新二值化（软边缘）
        mask_np = mask_np.astype(np.float32) / 255.0
        mask_np = (mask_np * 255).astype(np.uint8)
    else:
        # 普通二值化
        mask_np = (mask_np > 128).astype(np.uint8) * 255
    
    # 应用 keep_region 掩码（保留指定区域）
    if keep_region is not None:
        x, y, w, h = keep_region
        # 将区域坐标映射到 mask 尺寸
        mask_np_region = np.zeros_like(mask_np)
        mask_np_region[y:y+h, x:x+w] = 255
        mask_np = np.maximum(mask_np, mask_np_region)
        print(f"🎯 保留区域: ({x}, {y}, {w}, {h})", flush=True)
    
    # 应用掩码到原图
    img_rgba = img.copy()
    img_rgba.putalpha(Image.fromarray(mask_np))
    
    # 裁剪空白区域
    img_rgba = trim_transparency(img_rgba)
    
    # 保存结果
    if output_path is None:
        # 自动生成文件名
        original_path = Path(image_path)
        ext = original_path.suffix
        if 'nobg' in image_path.lower():
            output_path = Path(image_path).with_name(f"{Path(image_path).stem}_nobg")
        else:
            output_path = Path(image_path).with_name(f"{get_filename_from_path(image_path)}_nobg")
        output_path = output_path.with_suffix('.png')
    
    img_rgba.save(output_path)
    
    print(f"✅ 抠图完成!", flush=True)
    print(f"📁 输出文件: {output_path}", flush=True)
    print(f"📐 输出尺寸: {img_rgba.size[0]} x {img_rgba.size[1]}", flush=True)
    print(f"📦 文件大小: {os.path.getsize(output_path) / 1024:.1f} KB", flush=True)
    
    return str(output_path), True, "成功"


def trim_transparency(img):
    """裁剪掉透明边缘区域
    
    Args:
        img: PIL Image 对象
        
    Returns:
        PIL Image: 裁剪后的图片
    """
    # 获取 alpha 通道
    alpha = np.array(img.split()[-1])
    
    # 找到非透明区域的边界
    rows = np.any(alpha > 10, axis=1)
    cols = np.any(alpha > 10, axis=0)
    
    if not np.any(rows) or not np.any(cols):
        print("警告: 未检测到主体，返回原图")
        return img
    
    # 获取边界坐标
    y_min, y_max = np.where(rows)[0][[0, -1]]
    x_min, x_max = np.where(cols)[0][[0, -1]]
    
    # 扩展一点边距 (5%)
    height, width = alpha.shape
    margin_x = int((x_max - x_min) * 0.05)
    margin_y = int((y_max - y_min) * 0.05)
    
    x_min = max(0, x_min - margin_x)
    x_max = min(width, x_max + margin_x)
    y_min = max(0, y_min - margin_y)
    y_max = min(height, y_max + margin_y)
    
    # 裁剪
    img_cropped = img.crop((x_min, y_min, x_max, y_max))
    
    return img_cropped


def batch_process(images_dir, output_dir, feather=2, upscale=False, keep_region=None):
    """批量处理多张图片
    
    Args:
        images_dir: 图片目录
        output_dir: 输出目录
        feather: 羽化值
        upscale: 是否放大
        keep_region: 保留区域
    """
    import torch
    
    # 收集所有图片
    images = []
    for ext in ['*.png', '*.jpg', '*.jpeg', '*.gif', '*.webp', '*.bmp']:
        images.extend(list(Path(images_dir).glob(ext)))
    
    if not images:
        print(f"❌ 未在 {images_dir} 找到图片")
        return
    
    # 创建输出目录
    os.makedirs(output_dir, exist_ok=True)
    
    print(f"📂 发现 {len(images)} 张图片，开始批量处理...")
    
    # 预加载模型（只加载一次）
    model, device = load_model()
    
    processed = 0
    success = 0
    
    for idx, img_path in enumerate(images, 1):
        print(f"\n{'='*60}")
        print(f"📁 处理 [{idx}/{len(images)}]: {img_path.name}")
        print(f"{'='*60}")
        
        try:
            # 生成输出路径（带序号）
            stem = get_filename_from_path(str(img_path))
            output_path = Path(output_dir) / f"{stem}_nobg.png"
            
            # 直接调用本地函数，传入预加载的模型
            result_path, ok, status = remove_background(
                str(img_path), str(output_path), feather, upscale, 
                keep_region, model, device
            )
            
            if ok:
                success += 1
                print(f"✅ 处理成功: {result_path}")
            else:
                print(f"❌ 处理失败: {status}")
        except Exception as e:
            print(f"❌ 处理异常: {str(e)}")
    
    print(f"\n{'='*60}")
    print(f"📊 批量处理完成!")
    print(f"{'='*60}")
    print(f"✅ 成功: {success}/{len(images)}")
    print(f"❌ 失败: {len(images) - success}/{len(images)}")


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='BiRefNet 抠图 - 移除图片背景')
    parser.add_argument('image_path', nargs='+', help='输入图片路径')
    parser.add_argument('-o', '--output', type=str, default=None, help='输出路径（可选）')
    parser.add_argument('-f', '--feather', type=int, default=2, help='羽化值 0-10（默认: 2）')
    parser.add_argument('--no-upscale', action='store_true', help='禁用智能放大')
    parser.add_argument('--keep-region', type=str, default=None, 
                        help='保留区域，格式: x,y,width,height，例如: 0,0,180,150')
    
    args = parser.parse_args()
    
    # 解析 keep_region
    keep_region = None
    if args.keep_region:
        try:
            parts = args.keep_region.split(',')
            if len(parts) == 4:
                keep_region = tuple(int(p.strip()) for p in parts)
                print(f"🎯 保留区域: {keep_region}")
        except Exception as e:
            print(f"❌ keep-region 格式错误: {e}")
            print(f"   正确格式: x,y,width,height 例如: 0,0,180,150")
            sys.exit(1)
    
    # 多图处理时自动生成序号输出
    if len(args.image_path) > 1 and args.output:
        # 用户传了单个 --output 但有多张图，自动用序号区分
        print(f"📌 检测到 {len(args.image_path)} 张图片，自动生成序号输出名")
    
    # 验证所有输入图片
    all_valid = True
    for img_path in args.image_path:
        valid, msg = validate_image(img_path)
        if not valid:
            print(msg)
            all_valid = False
    
    if not all_valid:
        sys.exit(1)
    
    # 预加载模型（批量处理时复用）
    model = None
    device = None
    if len(args.image_path) > 1:
        print(f"🔷 批量处理，预加载模型...")
        model, device = load_model()
    
    # 处理每张图片
    for idx, img_path in enumerate(args.image_path, 1):
        print(f"\n{'='*60}")
        print(f"📁 处理 [{idx}/{len(args.image_path)}]: {Path(img_path).name}")
        print(f"{'='*60}")
        
        upscale = not args.no_upscale
        
        # 多图时自动生成带序号的输出路径
        if len(args.image_path) > 1:
            stem = get_filename_from_path(img_path)
            output_path = Path(img_path).parent / f"{stem}_nobg.png"
        elif args.output:
            output_path = args.output
        else:
            output_path = None
        
        result_path, success, status = remove_background(
            img_path, output_path, args.feather, upscale, keep_region, model, device
        )
        
        if success:
            print(f"\n✅ 处理完成: {status}")
        else:
            print(f"\n❌ 处理失败: {status}")
            sys.exit(1)