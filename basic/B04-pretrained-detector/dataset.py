#!/usr/bin/env python
"""数据集代码 —— 预训练目标检测模型推理基准（Benchmark）图像数据加载。

职责：
1. 递归查找 data/images 目录下的所有图片（.jpg/.jpeg/.png/.bmp/.webp）；
2. 按文件名排序，统一转换为 RGB 模式的 PIL.Image（模型输入格式要求）；
3. 无图片时抛出明确错误（提示放置图片），保证评测流程可诊断。

基准固定使用 10 张 COCO 风格测试图像（data/images/*.jpg），
输入输出规范：
    image : PIL.Image（RGB 模式，尺寸不限，送入模型前由 weights.transforms() 预处理）
    检测结果 : 每张图输出 boxes / labels / scores 三个 Tensor

用法：
    python dataset.py                 # 打印图像清单与规模
"""

from __future__ import annotations

from pathlib import Path

from PIL import Image, UnidentifiedImageError

SUPPORTED_IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
IMAGE_DIR = Path(__file__).resolve().parent / "data" / "images"


def find_images(input_dir=IMAGE_DIR):
    """递归查找输入目录中的图片，按路径排序返回。"""
    input_dir = Path(input_dir)
    if not input_dir.exists():
        raise FileNotFoundError(
            f"输入目录不存在：{input_dir.resolve()}\n请将测试图片放入 data/images 文件夹。"
        )
    if not input_dir.is_dir():
        raise NotADirectoryError(f"输入路径不是文件夹：{input_dir.resolve()}")

    image_paths = sorted(
        path for path in input_dir.rglob("*")
        if path.is_file() and path.suffix.lower() in SUPPORTED_IMAGE_SUFFIXES
    )
    if not image_paths:
        raise RuntimeError(
            f"{input_dir.resolve()} 中没有可处理的图片。\n"
            f"支持格式：{', '.join(sorted(SUPPORTED_IMAGE_SUFFIXES))}"
        )
    return image_paths


def load_image(image_path):
    """读取图片并转换为 RGB 模式。"""
    try:
        with Image.open(image_path) as image:
            return image.convert("RGB")
    except (UnidentifiedImageError, OSError) as exc:
        raise ValueError(f"无法读取图片：{image_path}") from exc


def load_benchmark():
    """加载基准图像，返回 [(image_path, PIL.Image), ...] 列表（按文件名排序）。"""
    paths = find_images()
    images = []
    for path in paths:
        images.append((path, load_image(path)))
    print(f"[dataset] 加载基准图像 {len(images)} 张: {paths[0].parent}")
    return images


if __name__ == "__main__":
    imgs = load_benchmark()
    for path, image in imgs:
        print(f"  {path.name:<24} size={image.size}  mode={image.mode}")
