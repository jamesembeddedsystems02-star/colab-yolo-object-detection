"""Plotting helpers for checking a YOLO dataset by eye.

Uses only Pillow + matplotlib, both preinstalled in Colab.
"""

from __future__ import annotations

import random
from pathlib import Path
from typing import Mapping, Sequence

import matplotlib.pyplot as plt
from PIL import Image, ImageDraw, ImageFont

from .dataset_tools import find_images, labels_dir_for, read_yolo_labels

# Colour-blind-friendly palette (Okabe-Ito), cycled per class.
PALETTE = ["#E69F00", "#56B4E9", "#009E73", "#F0E442", "#0072B2", "#D55E00", "#CC79A7", "#999999"]


def _font(size: int):
    try:
        return ImageFont.load_default(size=size)  # Pillow >= 10.1
    except TypeError:
        return ImageFont.load_default()


def draw_yolo_boxes(img: Image.Image, labels, class_names: Sequence[str], line_width: int | None = None) -> Image.Image:
    """Return a copy of ``img`` with YOLO-format boxes and class names drawn on it."""
    img = img.convert("RGB").copy()
    w, h = img.size
    lw = line_width or max(2, round(min(w, h) / 200))
    draw = ImageDraw.Draw(img)
    font = _font(max(12, round(min(w, h) / 35)))
    for cls, cx, cy, bw, bh in labels:
        x1, y1 = (cx - bw / 2) * w, (cy - bh / 2) * h
        x2, y2 = (cx + bw / 2) * w, (cy + bh / 2) * h
        colour = PALETTE[cls % len(PALETTE)]
        draw.rectangle([x1, y1, x2, y2], outline=colour, width=lw)
        name = class_names[cls] if 0 <= cls < len(class_names) else str(cls)
        bbox = draw.textbbox((x1, 0), name, font=font)
        ty = max(0, y1 - (bbox[3] - bbox[1]) - 4)
        bbox = draw.textbbox((x1, ty), name, font=font)
        draw.rectangle((bbox[0] - 2, bbox[1] - 2, bbox[2] + 2, bbox[3] + 2), fill=colour)
        draw.text((x1, ty), name, fill="black", font=font)
    return img


def plot_labelled_samples(
    images_dir: str | Path,
    class_names: Sequence[str],
    n: int = 9,
    cols: int = 3,
    seed: int | None = 0,
    figsize_per_cell: float = 4.0,
):
    """Show ``n`` random images from a split with their ground-truth boxes."""
    images = find_images(images_dir)
    if not images:
        raise FileNotFoundError(f"No images in {images_dir}")
    labels_dir = labels_dir_for(images_dir)
    picks = random.Random(seed).sample(images, min(n, len(images)))
    rows = (len(picks) + cols - 1) // cols
    fig, axes = plt.subplots(rows, cols, figsize=(cols * figsize_per_cell, rows * figsize_per_cell), squeeze=False)
    for ax in axes.flat:
        ax.axis("off")
    for ax, img_path in zip(axes.flat, picks):
        labels = read_yolo_labels(labels_dir / f"{img_path.stem}.txt")
        with Image.open(img_path) as im:
            ax.imshow(draw_yolo_boxes(im, labels, class_names))
        ax.set_title(f"{img_path.name}  ({len(labels)} boxes)", fontsize=9)
    fig.tight_layout()
    return fig


def plot_class_distribution(counts: Mapping[int, int], class_names: Sequence[str], title: str = "Boxes per class"):
    """Horizontal bar chart of box counts per class (spot class imbalance quickly)."""
    values = [counts.get(i, 0) for i in range(len(class_names))]
    fig, ax = plt.subplots(figsize=(7, max(2.0, 0.4 * len(class_names) + 1)))
    bars = ax.barh(class_names, values, color="#0072B2")
    ax.invert_yaxis()
    ax.bar_label(bars, padding=3, fontsize=9)
    ax.set_xlabel("boxes")
    ax.set_title(title)
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    return fig
