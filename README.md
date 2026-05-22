# BiRefNet Remove Background

使用 BiRefNet (Bidirectional Reference Network) 深度学习模型进行高质量图片背景移除。

## ✨ 特性

| 特性 | 说明 |
|------|------|
| 边缘羽化 | 0-10 可调，数值越大边缘越柔和 |
| 智能放大 | 小图自动放大，边缘更圆润 |
| 自动裁剪 | 抠图后自动裁剪空白区域 |
| GPU 加速 | 支持 Mac M4 (MPS) / NVIDIA (CUDA) |
| 本地处理 | 不上传网络，完全本地运行 |

## 📦 安装

```bash
# 克隆仓库
git clone https://github.com/<your-username>/birefnet-remove-bg.git
cd birefnet-remove-bg

# 安装依赖
pip install torch torchvision pillow numpy
```

## 🚀 使用方法

### 命令行

```bash
python3 birefnet_remove_bg.py <图片路径> [输出路径] [羽化值]
```

**参数说明：**

| 参数 | 说明 | 默认值 |
|------|------|--------|
| 图片路径 | 输入图片 | 必填 |
| 输出路径 | 输出文件 | `<原名>_nobg.png` |
| 羽化值 | 边缘柔和度 0-10 | 2 |

**示例：**

```bash
# 默认羽化2
python3 birefnet_remove_bg.py image.jpg

# 指定羽化5
python3 birefnet_remove_bg.py image.jpg output.png 5

# 硬边缘（无羽化）
python3 birefnet_remove_bg.py image.jpg output.png 0
```

### Python 代码调用

```python
from birefnet_remove_bg import remove_background

result = remove_background(
    image_path="image.jpg",
    output_path="output.png",  # 可选
    feather=2  # 羽化值 0-10
)
```

## 📊 智能放大策略

| 图片尺寸 | 放大倍数 | 说明 |
|---------|---------|------|
| < 1000px | 4x | 小图放大，边缘更圆润 |
| 1000-2000px | 2x | 中图放大2倍 |
| > 2000px | 1x | 大图不放大 |

## 🎨 羽化值参考

| 羽化值 | 效果 | 适用场景 |
|--------|------|----------|
| 0 | 硬边缘 | 精确边界、图标 |
| 2 | 轻微羽化 | 一般产品图（默认） |
| 5 | 中等羽化 | 人像、美食 |
| 10 | 强羽化 | 艺术感、柔和风格 |

## 💻 硬件要求

| 设备 | 支持 | 说明 |
|------|------|------|
| Mac M4 (MPS) | ✅ 推荐 | GPU 加速，秒级完成 |
| NVIDIA GPU (CUDA) | ✅ 支持 | GPU 加速 |
| CPU | ⚠️ 慢 | 仅无 GPU 时使用 |

## 📁 输入输出

| 项目 | 说明 |
|------|------|
| 支持格式 | PNG, JPG, JPEG, BMP, WEBP |
| 输出格式 | PNG (带透明通道) |
| 默认输出 | `<原文件名>_nobg.png` |

## 🛠️ 适用场景

- 🛒 电商产品图抠图
- 🧋 奶茶/美食素材处理
- 📱 小红书封面图制作
- 🎨 移除背景保留商品主体
- 🃏 卡片、海报等素材提取

## ⚠️ 注意事项

- 文字如果被识别为物体一部分会一起保留
- 模型会缓存到 `~/.cache/huggingface/hub/`
- 脚本会自动设置 HF 镜像源，国内下载无忧

## 📜 License

MIT License
