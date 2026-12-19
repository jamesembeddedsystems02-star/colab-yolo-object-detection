# YOLO26 Object Detection Course on Google Colab

**A hands-on course, from first detection to a deployable model.** Five Colab notebooks take you through the full computer-vision workflow with [Ultralytics YOLO26](https://docs.ultralytics.com/models/yolo26/): run a pretrained detector, build a clean dataset, train on your own classes, find where the model fails, and export it to ONNX / TensorRT for edge devices like NVIDIA Jetson.

Everything runs on the **free Colab T4 GPU**. You don't need to install anything, and every notebook runs end-to-end on a demo dataset before you plug in your own data.

```
 01 Detect  ──▶  02 Dataset  ──▶  03 Train  ──▶  04 Evaluate  ──▶  05 Export & deploy
 pretrained      YOLO format      fine-tune      per-class AP      ONNX · TensorRT
 + tracking      + label checks   YOLO26         + error review    + Jetson
```

## Notebooks

| # | Notebook | What you'll do | Open |
|---|---|---|---|
| 01 | [Quickstart: object detection](notebooks/01_quickstart_inference.ipynb) | Detect 80 COCO classes, read results as data, tune confidence, track cars in video, compare model sizes | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/jamesembeddedsystems02-star/colab-yolo-object-detection/blob/main/notebooks/01_quickstart_inference.ipynb) |
| 02 | [Prepare a custom dataset](notebooks/02_prepare_custom_dataset.ipynb) | Import from zip, Roboflow, Pascal VOC or COCO; split; auto-check labels; preview samples | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/jamesembeddedsystems02-star/colab-yolo-object-detection/blob/main/notebooks/02_prepare_custom_dataset.ipynb) |
| 03 | [Train YOLO26](notebooks/03_train_yolo26.ipynb) | Fine-tune on your classes, save runs to Drive, resume after disconnects, read training curves | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/jamesembeddedsystems02-star/colab-yolo-object-detection/blob/main/notebooks/03_train_yolo26.ipynb) |
| 04 | [Evaluate and predict](notebooks/04_evaluate_and_predict.ipynb) | Test-set mAP, per-class scores, PR/F1 curves, worst-image error analysis, batch predictions to CSV | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/jamesembeddedsystems02-star/colab-yolo-object-detection/blob/main/notebooks/04_evaluate_and_predict.ipynb) |
| 05 | [Export and deploy](notebooks/05_export_and_deploy.ipynb) | ONNX export + check, NMS-free end-to-end inference in plain numpy/ONNX Runtime, speed comparison, TensorRT, Jetson | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/jamesembeddedsystems02-star/colab-yolo-object-detection/blob/main/notebooks/05_export_and_deploy.ipynb) |

## Quick start

1. Click **Open in Colab** on notebook 01.
2. **Runtime → Change runtime type → T4 GPU**.
3. **Runtime → Run all**.

Notebooks 02–05 save to `MyDrive/yolo-colab/` on your Google Drive, so your datasets, training runs and exports survive Colab disconnects. Notebooks 04 and 05 automatically pick up the newest model trained in 03.

## Bring your own data

Notebook 02 accepts any of these and converts it to the standard YOLO layout:

| Source | Typical origin |
|---|---|
| **Zip with `data.yaml`** | Roboflow / Ultralytics export (handles Roboflow's `train/images`, `valid/images` layout) |
| **Zip with `images/` + `labels/`** | LabelImg or hand-made YOLO labels, plus a `classes.txt` |
| **Roboflow API** | Any Roboflow project (API key stored in Colab **Secrets**) |
| **Pascal VOC XML** | LabelImg, CVAT "PASCAL VOC 1.1" export |
| **COCO JSON** | CVAT, Label Studio, most public datasets |

It then checks every label for the classic silent failures (class IDs out of range, pixel coordinates instead of normalised ones, zero-size boxes, segmentation polygons in a detection set) before you spend GPU time on training.

<details>
<summary><b>The YOLO label format in 30 seconds</b></summary>

One `.txt` per image, same file name, one line per object:

```
<class_id> <x_center> <y_center> <width> <height>
   0         0.481      0.630      0.214    0.305
```

The four box values are normalised to 0–1 by the image width and height. An empty or missing `.txt` means a background image with no objects. See [`configs/data.example.yaml`](configs/data.example.yaml) for the matching `data.yaml`.
</details>

## Why YOLO26 matters for edge deployment

YOLO26 can predict final boxes directly, **without Non-Maximum Suppression**. When you export with `nms=False`, the ONNX model outputs a fixed `(1, max_det, 6)` tensor of `x1, y1, x2, y2, score, class`, so the code on your device is just *letterbox → run → threshold*. Notebook 05 implements that pipeline in about 30 lines of numpy, checks it against Ultralytics, and covers building TensorRT engines on a Jetson. That includes the caveats for the original Jetson Nano: JetPack 4 ships TensorRT 8.2, which can't build the end-to-end graph, so use the raw export there.

## Repository layout

```
├── notebooks/            # the five Colab notebooks (run in order)
├── src/yolo_colab/       # dataset helpers used by notebook 02
│   ├── dataset_tools.py  #   VOC/COCO → YOLO, split, data.yaml, label checks, Roboflow layout fix
│   └── viz.py            #   ground-truth previews, class distribution chart
├── tests/                # pytest suite for the helpers
├── configs/              # example data.yaml
└── requirements.txt      # for running outside Colab
```

## Colab tips and troubleshooting

| Problem | Fix |
|---|---|
| `No GPU found` | Runtime → Change runtime type → **T4 GPU**, then re-run the setup cell |
| Runtime disconnected during training | Re-run setup + Drive cells in notebook 03, set `RESUME = True`, run the resume cell |
| `CUDA out of memory` | Lower `BATCH` (16 → 8) or `IMGSZ`, or set `BATCH = -1` for AutoBatch |
| Training is slow | Keep datasets on local disk (`/content/datasets`), not Drive. Notebook 03 unzips there for you |
| Low mAP on one class | Check notebook 04's per-class table and worst images. Usually the fix is more or better labels for that class |
| Low mAP on small objects | Train with a larger `IMGSZ` (960 or 1280) |
| Label check reports pixel coordinates | Your export wasn't in YOLO format. Re-export, or convert with `DATASET_SOURCE = "voc"` / `"coco"` |

## Run locally

```bash
git clone https://github.com/jamesembeddedsystems02-star/colab-yolo-object-detection.git
cd colab-yolo-object-detection
pip install -r requirements.txt
pytest -q                      # helper tests
jupyter lab notebooks/
```

The notebooks detect when they're running outside Colab and skip the Drive and upload steps.

## Credits

- [Ultralytics YOLO](https://github.com/ultralytics/ultralytics), licensed under AGPL-3.0 (an enterprise license is available from Ultralytics for closed-source commercial use).
- African Wildlife demo dataset, distributed by Ultralytics.
- Sample traffic video: [intel-iot-devkit/sample-videos](https://github.com/intel-iot-devkit/sample-videos) (CC-BY-4.0), downloaded at runtime, not included in this repo.

---

Created by **James Garapati**. If this course helped you, star the repo and share it with someone learning computer vision.

## Related projects

- [Jetson Nano Simulator Online: JetSim](https://github.com/jamesembeddedsystems02-star/jetson-nano-virtual-Simulator-)
