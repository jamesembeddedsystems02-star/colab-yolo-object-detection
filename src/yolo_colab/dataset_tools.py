"""Dataset helpers for YOLO object detection.

Everything here is plain Python (plus PyYAML) so it runs the same in Colab,
Kaggle or on your laptop. The functions cover the boring-but-critical part of
any detection project:

* converting Pascal VOC XML or COCO JSON annotations to YOLO ``.txt`` labels
* splitting a flat folder of images + labels into train / val / test
* writing the ``data.yaml`` file Ultralytics expects
* sanity-checking labels before you burn GPU time on a broken dataset

YOLO label format (one ``.txt`` per image, one line per object)::

    <class_id> <x_center> <y_center> <width> <height>

All four box values are normalised to 0..1 by the image width / height.
"""

from __future__ import annotations

import json
import random
import shutil
import xml.etree.ElementTree as ET
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterable, Sequence

import yaml

IMG_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff"}
SPLITS = ("train", "val", "test")


# --------------------------------------------------------------------------- #
# Small helpers
# --------------------------------------------------------------------------- #
def find_images(folder: str | Path, recursive: bool = False) -> list[Path]:
    """Return image files in ``folder`` sorted by name."""
    folder = Path(folder)
    pattern = "**/*" if recursive else "*"
    return sorted(p for p in folder.glob(pattern) if p.suffix.lower() in IMG_EXTS and p.is_file())


def xyxy_to_yolo(x1: float, y1: float, x2: float, y2: float, img_w: float, img_h: float) -> tuple[float, float, float, float]:
    """Convert absolute corner coordinates to a normalised YOLO box (cx, cy, w, h)."""
    if img_w <= 0 or img_h <= 0:
        raise ValueError(f"Image size must be positive, got {img_w}x{img_h}")
    # Clip to the image so slightly-out-of-bounds annotations stay valid.
    x1, x2 = sorted((max(0.0, min(x1, img_w)), max(0.0, min(x2, img_w))))
    y1, y2 = sorted((max(0.0, min(y1, img_h)), max(0.0, min(y2, img_h))))
    return ((x1 + x2) / 2 / img_w, (y1 + y2) / 2 / img_h, (x2 - x1) / img_w, (y2 - y1) / img_h)


def _format_line(cls_id: int, box: Sequence[float]) -> str:
    return f"{cls_id} " + " ".join(f"{v:.6f}" for v in box)


# --------------------------------------------------------------------------- #
# Converters
# --------------------------------------------------------------------------- #
def voc_to_yolo(
    xml_dir: str | Path,
    labels_out: str | Path,
    class_names: Sequence[str] | None = None,
    skip_difficult: bool = False,
) -> list[str]:
    """Convert a folder of Pascal VOC ``.xml`` files to YOLO ``.txt`` labels.

    Args:
        xml_dir: Folder containing one VOC XML file per image.
        labels_out: Output folder for the YOLO ``.txt`` files.
        class_names: Fixed class order. If ``None``, classes found in the XML
            files are collected and sorted alphabetically.
        skip_difficult: Drop objects marked ``<difficult>1</difficult>``.

    Returns:
        The class list, in the order used for the class ids.
    """
    xml_files = sorted(Path(xml_dir).glob("*.xml"))
    if not xml_files:
        raise FileNotFoundError(f"No .xml files found in {xml_dir}")

    parsed = []
    found: set[str] = set()
    for xf in xml_files:
        root = ET.parse(xf).getroot()
        size = root.find("size")
        if size is None:
            raise ValueError(f"{xf.name}: missing <size> element")
        w = float(size.findtext("width", "0"))
        h = float(size.findtext("height", "0"))
        objects = []
        for obj in root.iter("object"):
            if skip_difficult and obj.findtext("difficult", "0").strip() == "1":
                continue
            name = obj.findtext("name", "").strip()
            bb = obj.find("bndbox")
            if not name or bb is None:
                continue
            coords = [float(bb.findtext(k, "0")) for k in ("xmin", "ymin", "xmax", "ymax")]
            objects.append((name, coords))
            found.add(name)
        parsed.append((xf.stem, w, h, objects))

    names = list(class_names) if class_names is not None else sorted(found)
    index = {n: i for i, n in enumerate(names)}
    unknown = found - set(index)
    if unknown:
        raise ValueError(f"Classes in XML but not in class_names: {sorted(unknown)}")

    out = Path(labels_out)
    out.mkdir(parents=True, exist_ok=True)
    for stem, w, h, objects in parsed:
        lines = [_format_line(index[n], xyxy_to_yolo(*c, w, h)) for n, c in objects]
        (out / f"{stem}.txt").write_text("\n".join(lines) + ("\n" if lines else ""))
    return names


def coco_to_yolo(coco_json: str | Path, labels_out: str | Path, skip_crowd: bool = True) -> list[str]:
    """Convert a COCO-format ``instances.json`` to YOLO ``.txt`` labels.

    COCO category ids are often non-contiguous (1, 2, 5, 90...). They are
    remapped to 0..N-1 in ascending id order. Images without annotations get an
    empty label file, which YOLO treats as a background image.

    Returns:
        The class list, in the order used for the class ids.
    """
    data = json.loads(Path(coco_json).read_text())
    cats = sorted(data["categories"], key=lambda c: c["id"])
    cat_to_idx = {c["id"]: i for i, c in enumerate(cats)}
    names = [c["name"] for c in cats]

    images = {img["id"]: img for img in data["images"]}
    per_image: dict[int, list[str]] = {img_id: [] for img_id in images}
    for ann in data.get("annotations", []):
        if skip_crowd and ann.get("iscrowd", 0):
            continue
        img = images.get(ann["image_id"])
        if img is None:
            continue
        x, y, bw, bh = ann["bbox"]  # COCO bbox = top-left x, y, width, height (pixels)
        if bw <= 0 or bh <= 0:
            continue
        box = xyxy_to_yolo(x, y, x + bw, y + bh, img["width"], img["height"])
        per_image[ann["image_id"]].append(_format_line(cat_to_idx[ann["category_id"]], box))

    out = Path(labels_out)
    out.mkdir(parents=True, exist_ok=True)
    for img_id, lines in per_image.items():
        stem = Path(images[img_id]["file_name"]).stem
        (out / f"{stem}.txt").write_text("\n".join(lines) + ("\n" if lines else ""))
    return names


# --------------------------------------------------------------------------- #
# Split + data.yaml
# --------------------------------------------------------------------------- #
def split_dataset(
    images_dir: str | Path,
    labels_dir: str | Path,
    out_dir: str | Path,
    ratios: Sequence[float] = (0.8, 0.1, 0.1),
    seed: int = 42,
    move: bool = False,
) -> dict[str, int]:
    """Split a flat images/labels folder pair into the standard YOLO layout.

    Creates ``out_dir/images/{train,val,test}`` and ``out_dir/labels/{...}``.
    Images with no matching label file are kept as background images.

    Args:
        ratios: Fractions for (train, val, test). A test ratio of 0 skips the
            test split. Must sum to 1.
        seed: Random seed so the split is reproducible.
        move: Move files instead of copying (saves disk space in Colab).

    Returns:
        Number of images in each split.
    """
    if len(ratios) != 3 or abs(sum(ratios) - 1.0) > 1e-6 or any(r < 0 for r in ratios):
        raise ValueError(f"ratios must be three non-negative numbers summing to 1, got {ratios}")

    images = find_images(images_dir)
    if not images:
        raise FileNotFoundError(f"No images found in {images_dir}")

    rng = random.Random(seed)
    shuffled = images[:]
    rng.shuffle(shuffled)

    n = len(shuffled)
    n_train = round(n * ratios[0])
    n_val = round(n * ratios[1])
    if ratios[2] == 0:
        n_val = n - n_train
    buckets = {
        "train": shuffled[:n_train],
        "val": shuffled[n_train : n_train + n_val],
        "test": shuffled[n_train + n_val :],
    }

    transfer = shutil.move if move else shutil.copy2
    out = Path(out_dir)
    labels_dir = Path(labels_dir)
    counts = {}
    for split, files in buckets.items():
        if not files:
            continue
        (out / "images" / split).mkdir(parents=True, exist_ok=True)
        (out / "labels" / split).mkdir(parents=True, exist_ok=True)
        for img in files:
            transfer(str(img), str(out / "images" / split / img.name))
            lbl = labels_dir / f"{img.stem}.txt"
            if lbl.exists():
                transfer(str(lbl), str(out / "labels" / split / lbl.name))
        counts[split] = len(files)
    return counts


def write_data_yaml(dataset_root: str | Path, class_names: Sequence[str], yaml_path: str | Path | None = None) -> Path:
    """Write the ``data.yaml`` Ultralytics needs for training.

    Only splits that exist under ``dataset_root/images`` are listed.
    """
    root = Path(dataset_root).resolve()
    cfg: dict = {"path": str(root)}
    for split in SPLITS:
        if (root / "images" / split).is_dir():
            cfg[split] = f"images/{split}"
    if "train" not in cfg or "val" not in cfg:
        raise FileNotFoundError(f"{root} needs at least images/train and images/val")
    cfg["names"] = {i: n for i, n in enumerate(class_names)}

    yaml_path = Path(yaml_path) if yaml_path else root / "data.yaml"
    yaml_path.write_text(yaml.safe_dump(cfg, sort_keys=False, allow_unicode=True))
    return yaml_path


def _resolve_split(root: Path, yaml_dir: Path, rel: str) -> Path:
    """Find a split folder the way Ultralytics does, including Roboflow's ``../train/images``."""
    p = Path(rel)
    if p.is_absolute():
        return p
    candidates = [root / p, yaml_dir / p]
    if rel.startswith("../"):
        candidates += [root / rel[3:], yaml_dir / rel[3:]]
    for c in candidates:
        if c.is_dir():
            return c.resolve()
    return (root / p).resolve()


def load_data_yaml(yaml_path: str | Path) -> tuple[Path, dict[str, Path], list[str]]:
    """Read a ``data.yaml`` and return (root, {split: images_dir}, class_names).

    Handles both the standard layout (``path`` + ``images/train``) and
    Roboflow exports (``train: ../train/images``, ``val: ../valid/images``).
    """
    yaml_path = Path(yaml_path).resolve()
    cfg = yaml.safe_load(yaml_path.read_text())
    root = Path(cfg.get("path") or yaml_path.parent)
    if not root.is_absolute():
        root = (yaml_path.parent / root).resolve()
    splits = {}
    for split in SPLITS:
        rel = cfg.get(split)
        if isinstance(rel, list):
            raise ValueError(f"'{split}' lists several folders; merge them into one folder per split first")
        if isinstance(rel, str) and rel.strip():
            if rel.endswith(".txt"):
                raise ValueError(f"'{split}' points to an image-list .txt file; use one folder per split instead")
            splits[split] = _resolve_split(root, yaml_path.parent, rel)
    names = cfg["names"]
    names = [names[k] for k in sorted(names)] if isinstance(names, dict) else list(names)
    return root, splits, names


def standardize_dataset(src_yaml: str | Path, out_dir: str | Path, move: bool = False) -> Path:
    """Copy any YOLO dataset into the standard ``images/<split>`` + ``labels/<split>`` layout.

    Use this on Roboflow exports or hand-made folders so every later step (and
    the zip you store on Google Drive) has one predictable structure.

    Returns:
        Path to the new ``data.yaml`` inside ``out_dir``.
    """
    _, splits, names = load_data_yaml(src_yaml)
    if "train" not in splits or "val" not in splits:
        raise ValueError(f"{src_yaml} must define at least 'train' and 'val'")
    transfer = shutil.move if move else shutil.copy2
    out = Path(out_dir)
    for split, img_dir in splits.items():
        if not img_dir.is_dir():
            raise FileNotFoundError(f"{split}: folder not found: {img_dir}")
        lbl_dir = labels_dir_for(img_dir)
        (out / "images" / split).mkdir(parents=True, exist_ok=True)
        (out / "labels" / split).mkdir(parents=True, exist_ok=True)
        for img in find_images(img_dir):
            transfer(str(img), str(out / "images" / split / img.name))
            lbl = lbl_dir / f"{img.stem}.txt"
            if lbl.exists():
                transfer(str(lbl), str(out / "labels" / split / lbl.name))
    return write_data_yaml(out, names)


def labels_dir_for(images_dir: str | Path) -> Path:
    """Ultralytics rule: replace the last ``images`` path component with ``labels``."""
    parts = list(Path(images_dir).parts)
    for i in range(len(parts) - 1, -1, -1):
        if parts[i] == "images":
            parts[i] = "labels"
            return Path(*parts)
    raise ValueError(f"No 'images' folder in path {images_dir}")


# --------------------------------------------------------------------------- #
# Label checks
# --------------------------------------------------------------------------- #
@dataclass
class SplitReport:
    images: int = 0
    labelled: int = 0
    background: int = 0  # image with an empty or missing label file
    missing_labels: int = 0
    boxes: int = 0
    class_counts: Counter = field(default_factory=Counter)
    errors: list[str] = field(default_factory=list)


def check_split(images_dir: str | Path, num_classes: int, max_errors: int = 20) -> SplitReport:
    """Validate every label file for one split and count boxes per class."""
    images_dir = Path(images_dir)
    labels_dir = labels_dir_for(images_dir)
    rep = SplitReport()
    for img in find_images(images_dir):
        rep.images += 1
        lbl = labels_dir / f"{img.stem}.txt"
        if not lbl.exists():
            rep.missing_labels += 1
            rep.background += 1
            continue
        lines = [ln.split() for ln in lbl.read_text().splitlines() if ln.strip()]
        if not lines:
            rep.background += 1
            continue
        rep.labelled += 1
        for ln_no, parts in enumerate(lines, 1):
            problem = _check_line(parts, num_classes)
            if problem:
                if len(rep.errors) < max_errors:
                    rep.errors.append(f"{lbl.name}:{ln_no}: {problem}")
                continue
            rep.boxes += 1
            rep.class_counts[int(parts[0])] += 1
    return rep


def _check_line(parts: list[str], num_classes: int) -> str | None:
    if len(parts) != 5:
        return f"expected 5 values, got {len(parts)} (segmentation polygons are not valid for detection)"
    try:
        cls = int(parts[0])
        cx, cy, w, h = map(float, parts[1:])
    except ValueError:
        return "non-numeric value"
    if not 0 <= cls < num_classes:
        return f"class id {cls} outside 0..{num_classes - 1}"
    if not all(0.0 <= v <= 1.0 for v in (cx, cy, w, h)):
        return "box values must be normalised to 0..1 (are these pixel coordinates?)"
    if w <= 0 or h <= 0:
        return "zero-size box"
    return None


def check_dataset(yaml_path: str | Path, verbose: bool = True) -> dict[str, SplitReport]:
    """Run :func:`check_split` on every split in a ``data.yaml`` and print a summary."""
    _, splits, names = load_data_yaml(yaml_path)
    reports = {s: check_split(d, len(names)) for s, d in splits.items()}
    if verbose:
        print_report(reports, names)
    return reports


def print_report(reports: dict[str, SplitReport], names: Sequence[str]) -> None:
    header = f"{'split':<6} {'images':>7} {'labelled':>9} {'background':>11} {'boxes':>7} {'errors':>7}"
    print(header)
    print("-" * len(header))
    for split, r in reports.items():
        print(f"{split:<6} {r.images:>7} {r.labelled:>9} {r.background:>11} {r.boxes:>7} {len(r.errors):>7}")
    print()
    total = Counter()
    for r in reports.values():
        total.update(r.class_counts)
    width = max((len(n) for n in names), default=5)
    print("Boxes per class (all splits):")
    for i, n in enumerate(names):
        print(f"  {i:>3}  {n:<{width}}  {total.get(i, 0):>7}")
    problems = [(s, e) for s, r in reports.items() for e in r.errors]
    if problems:
        print(f"\nFirst {len(problems)} label problems:")
        for s, e in problems:
            print(f"  [{s}] {e}")
    else:
        print("\nNo label problems found.")


def class_counts(reports: dict[str, SplitReport]) -> Counter:
    total = Counter()
    for r in reports.values():
        total.update(r.class_counts)
    return total


def read_yolo_labels(label_path: str | Path) -> list[tuple[int, float, float, float, float]]:
    """Parse one YOLO label file into ``(cls, cx, cy, w, h)`` tuples (invalid lines skipped)."""
    p = Path(label_path)
    if not p.exists():
        return []
    rows = []
    for ln in p.read_text().splitlines():
        parts = ln.split()
        if len(parts) == 5:
            try:
                rows.append((int(parts[0]), *map(float, parts[1:])))
            except ValueError:
                continue
    return rows


__all__: Iterable[str] = [
    "IMG_EXTS",
    "find_images",
    "xyxy_to_yolo",
    "voc_to_yolo",
    "coco_to_yolo",
    "split_dataset",
    "write_data_yaml",
    "load_data_yaml",
    "standardize_dataset",
    "labels_dir_for",
    "check_split",
    "check_dataset",
    "print_report",
    "class_counts",
    "read_yolo_labels",
    "SplitReport",
]
