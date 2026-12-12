"""Unit tests for src/yolo_colab/dataset_tools.py. Run with: pytest -q"""

import json
import sys
from pathlib import Path

import pytest
import yaml
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from yolo_colab import dataset_tools as dt  # noqa: E402


def _img(path: Path, size=(100, 50)):
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.new("RGB", size, "gray").save(path)
    return path


def _values(line: str):
    parts = line.split()
    return int(parts[0]), [float(v) for v in parts[1:]]


# ----------------------------------------------------------------- xyxy_to_yolo
def test_xyxy_to_yolo_centre_box():
    assert dt.xyxy_to_yolo(25, 10, 75, 40, 100, 50) == pytest.approx((0.5, 0.5, 0.5, 0.6))


def test_xyxy_to_yolo_clips_and_orders():
    # Swapped corners and out-of-bounds values are fixed up.
    assert dt.xyxy_to_yolo(120, 60, -10, -5, 100, 50) == pytest.approx((0.5, 0.5, 1.0, 1.0))


def test_xyxy_to_yolo_rejects_bad_size():
    with pytest.raises(ValueError):
        dt.xyxy_to_yolo(0, 0, 1, 1, 0, 10)


# ----------------------------------------------------------------- VOC
VOC = """<annotation><filename>{stem}.jpg</filename>
<size><width>100</width><height>50</height><depth>3</depth></size>
{objects}</annotation>"""
OBJ = "<object><name>{n}</name><difficult>{d}</difficult><bndbox><xmin>{x1}</xmin><ymin>{y1}</ymin><xmax>{x2}</xmax><ymax>{y2}</ymax></bndbox></object>"


def _voc(dir_: Path, stem: str, objs):
    dir_.mkdir(parents=True, exist_ok=True)
    body = "".join(OBJ.format(n=n, d=d, x1=a, y1=b, x2=c, y2=e) for n, d, a, b, c, e in objs)
    (dir_ / f"{stem}.xml").write_text(VOC.format(stem=stem, objects=body))


def test_voc_to_yolo_sorted_classes(tmp_path):
    _voc(tmp_path / "xml", "a", [("zebra", 0, 25, 10, 75, 40), ("cat", 0, 0, 0, 10, 10)])
    _voc(tmp_path / "xml", "b", [])
    names = dt.voc_to_yolo(tmp_path / "xml", tmp_path / "labels")
    assert names == ["cat", "zebra"]
    lines = (tmp_path / "labels" / "a.txt").read_text().splitlines()
    cls, box = _values(lines[0])
    assert cls == 1 and box == pytest.approx([0.5, 0.5, 0.5, 0.6])
    assert (tmp_path / "labels" / "b.txt").read_text() == ""


def test_voc_to_yolo_fixed_order_and_difficult(tmp_path):
    _voc(tmp_path / "xml", "a", [("zebra", 1, 25, 10, 75, 40), ("cat", 0, 0, 0, 10, 10)])
    names = dt.voc_to_yolo(tmp_path / "xml", tmp_path / "labels", ["zebra", "cat"], skip_difficult=True)
    assert names == ["zebra", "cat"]
    lines = (tmp_path / "labels" / "a.txt").read_text().splitlines()
    assert len(lines) == 1 and lines[0].startswith("1 ")


def test_voc_to_yolo_unknown_class(tmp_path):
    _voc(tmp_path / "xml", "a", [("dog", 0, 0, 0, 10, 10)])
    with pytest.raises(ValueError, match="dog"):
        dt.voc_to_yolo(tmp_path / "xml", tmp_path / "labels", ["cat"])


# ----------------------------------------------------------------- COCO
def test_coco_to_yolo_remaps_ids(tmp_path):
    coco = {
        "images": [
            {"id": 1, "file_name": "x/one.jpg", "width": 100, "height": 50},
            {"id": 2, "file_name": "two.png", "width": 100, "height": 50},
        ],
        "categories": [{"id": 90, "name": "truck"}, {"id": 3, "name": "car"}],
        "annotations": [
            {"id": 1, "image_id": 1, "category_id": 90, "bbox": [25, 10, 50, 30], "iscrowd": 0},
            {"id": 2, "image_id": 1, "category_id": 3, "bbox": [0, 0, 10, 10], "iscrowd": 1},
            {"id": 3, "image_id": 1, "category_id": 3, "bbox": [0, 0, 0, 10], "iscrowd": 0},
        ],
    }
    js = tmp_path / "instances.json"
    js.write_text(json.dumps(coco))
    names = dt.coco_to_yolo(js, tmp_path / "labels")
    assert names == ["car", "truck"]  # ascending category id: 3, 90
    lines = (tmp_path / "labels" / "one.txt").read_text().splitlines()
    assert len(lines) == 1  # crowd and zero-width boxes dropped
    cls, box = _values(lines[0])
    assert cls == 1 and box == pytest.approx([0.5, 0.5, 0.5, 0.6])
    assert (tmp_path / "labels" / "two.txt").read_text() == ""


# ----------------------------------------------------------------- split + yaml + check
def _flat_dataset(root: Path, n=20):
    for i in range(n):
        _img(root / "images" / f"img{i:02d}.jpg")
        if i % 5:  # every 5th image has no label -> background
            (root / "labels").mkdir(parents=True, exist_ok=True)
            (root / "labels" / f"img{i:02d}.txt").write_text(f"{i % 2} 0.5 0.5 0.2 0.2\n")


def test_split_write_yaml_and_check(tmp_path):
    _flat_dataset(tmp_path / "raw")
    counts = dt.split_dataset(tmp_path / "raw/images", tmp_path / "raw/labels", tmp_path / "ds", (0.7, 0.2, 0.1), seed=1)
    assert counts == {"train": 14, "val": 4, "test": 2}
    assert len(list((tmp_path / "raw/images").iterdir())) == 20  # copied, not moved

    yml = dt.write_data_yaml(tmp_path / "ds", ["cat", "dog"])
    cfg = yaml.safe_load(yml.read_text())
    assert cfg["train"] == "images/train" and cfg["test"] == "images/test"
    assert cfg["names"] == {0: "cat", 1: "dog"}

    reports = dt.check_dataset(yml, verbose=False)
    assert sum(r.images for r in reports.values()) == 20
    assert sum(r.background for r in reports.values()) == 4
    assert sum(r.boxes for r in reports.values()) == 16
    assert all(not r.errors for r in reports.values())


def test_split_reproducible_and_no_test(tmp_path):
    _flat_dataset(tmp_path / "raw", n=10)
    a = dt.split_dataset(tmp_path / "raw/images", tmp_path / "raw/labels", tmp_path / "a", (0.8, 0.2, 0.0), seed=7)
    b = dt.split_dataset(tmp_path / "raw/images", tmp_path / "raw/labels", tmp_path / "b", (0.8, 0.2, 0.0), seed=7)
    assert a == b == {"train": 8, "val": 2}
    assert sorted(p.name for p in (tmp_path / "a/images/val").iterdir()) == sorted(
        p.name for p in (tmp_path / "b/images/val").iterdir()
    )
    assert not (tmp_path / "a/images/test").exists()


def test_split_bad_ratios(tmp_path):
    with pytest.raises(ValueError):
        dt.split_dataset(tmp_path, tmp_path, tmp_path / "out", (0.5, 0.2, 0.2))


def test_check_split_flags_bad_lines(tmp_path):
    _img(tmp_path / "ds/images/train/a.jpg")
    (tmp_path / "ds/labels/train").mkdir(parents=True)
    (tmp_path / "ds/labels/train/a.txt").write_text(
        "0 0.5 0.5 0.2 0.2\n"  # ok
        "5 0.5 0.5 0.2 0.2\n"  # class out of range
        "0 50 40 20 20\n"  # pixel coords
        "0 0.5 0.5 0 0.2\n"  # zero width
        "0 0.1 0.1 0.2 0.1 0.3 0.3\n"  # polygon
    )
    rep = dt.check_split(tmp_path / "ds/images/train", num_classes=2)
    assert rep.boxes == 1 and len(rep.errors) == 4
    joined = " ".join(rep.errors)
    assert "class id 5" in joined and "normalised" in joined and "zero-size" in joined and "polygons" in joined


def test_labels_dir_for_uses_last_images_component():
    assert dt.labels_dir_for("/data/images/proj/images/train") == Path("/data/images/proj/labels/train")
    with pytest.raises(ValueError):
        dt.labels_dir_for("/data/pics/train")


def test_load_data_yaml_relative_path_and_list_names(tmp_path):
    (tmp_path / "images/train").mkdir(parents=True)
    (tmp_path / "images/val").mkdir(parents=True)
    (tmp_path / "data.yaml").write_text("path: .\ntrain: images/train\nval: images/val\nnames: [a, b]\n")
    root, splits, names = dt.load_data_yaml(tmp_path / "data.yaml")
    assert root == tmp_path.resolve()
    assert splits["val"] == tmp_path.resolve() / "images/val"
    assert names == ["a", "b"]


def test_standardize_roboflow_layout(tmp_path):
    rf = tmp_path / "rf"
    for split in ("train", "valid"):
        for i in range(3):
            _img(rf / split / "images" / f"{split}{i}.jpg")
            (rf / split / "labels").mkdir(parents=True, exist_ok=True)
            (rf / split / "labels" / f"{split}{i}.txt").write_text("0 0.5 0.5 0.2 0.2\n")
    (rf / "data.yaml").write_text("train: ../train/images\nval: ../valid/images\nnc: 1\nnames: ['pothole']\n")

    root, splits, names = dt.load_data_yaml(rf / "data.yaml")
    assert splits["val"] == (rf / "valid/images").resolve() and names == ["pothole"]

    new_yaml = dt.standardize_dataset(rf / "data.yaml", tmp_path / "std")
    cfg = yaml.safe_load(new_yaml.read_text())
    assert cfg["val"] == "images/val" and "test" not in cfg
    reports = dt.check_dataset(new_yaml, verbose=False)
    assert reports["train"].boxes == 3 and reports["val"].boxes == 3


def test_load_data_yaml_rejects_lists(tmp_path):
    (tmp_path / "data.yaml").write_text("path: .\ntrain: [a/images, b/images]\nval: v/images\nnames: [x]\n")
    with pytest.raises(ValueError, match="several folders"):
        dt.load_data_yaml(tmp_path / "data.yaml")


def test_viz_draws_without_error(tmp_path):
    import matplotlib

    matplotlib.use("Agg")
    from yolo_colab import viz

    _img(tmp_path / "ds/images/val/a.jpg", (200, 120))
    (tmp_path / "ds/labels/val").mkdir(parents=True)
    (tmp_path / "ds/labels/val/a.txt").write_text("0 0.5 0.5 0.4 0.4\n1 0.2 0.2 0.1 0.1\n")
    fig = viz.plot_labelled_samples(tmp_path / "ds/images/val", ["cat", "dog"], n=4)
    assert len(fig.axes) == 3  # 1 image, 3 columns
    fig2 = viz.plot_class_distribution({0: 3, 1: 1}, ["cat", "dog"])
    assert fig2 is not None
