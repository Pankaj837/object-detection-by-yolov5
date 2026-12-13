# Pedestrian Detection & Tracking with YOLOv5 + DeepSORT

![Python](https://img.shields.io/badge/Python-3.10+-3776AB?logo=python&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-EE4C2C?logo=pytorch&logoColor=white)
![YOLOv5](https://img.shields.io/badge/YOLOv5-Ultralytics-00FFFF)
![OpenCV](https://img.shields.io/badge/OpenCV-5C3EE8?logo=opencv&logoColor=white)
![License](https://img.shields.io/badge/License-MIT-green)

A computer-vision project that goes from deep-learning foundations to an end-to-end **pedestrian detection and
multi-object tracking pipeline**: a YOLOv5 detector fine-tuned on **MOT17**, combined with **DeepSORT** to keep a
consistent ID on every person across video frames and extract their trajectories.

## Results

YOLOv5s fine-tuned on MOT17 pedestrians (10 epochs, 640 px, batch 16), validation set:

| Precision | Recall | mAP@0.5 | mAP@0.5:0.95 |
|:---:|:---:|:---:|:---:|
| 0.930 | 0.788 | **0.904** | **0.620** |

| Training curves | Validation predictions |
| :---: | :---: |
| ![results](week4/results_12/results.png) | ![predictions](week4/results_12/val_batch0_pred.jpg) |

PR, F1 and confusion-matrix plots, hyperparameters and per-epoch metrics are in
[`week4/results_12/`](week4/results_12/). Tracked output videos are in
[`week4/videos_processed/`](week4/videos_processed/) (`.avi`, download to view).

## Pipeline

1. **Detect:** the fine-tuned YOLOv5 model finds pedestrians in each frame
   ([`week4/yolov5final.ipynb`](week4/yolov5final.ipynb))
2. **Track:** DeepSORT (`deep-sort-realtime`) associates detections across frames using motion and appearance, giving
   each person a stable ID ([`week4/object_tracking.ipynb`](week4/object_tracking.ipynb))
3. **Analyse:** per-ID trajectories are drawn over the video to model normal pedestrian motion, as a surveillance
   system would

## Weekly progress

| Week | Topics | Notes |
|---|---|---|
| 1 | Neural networks and backprop, CNNs, PyTorch tutorials, OpenCV basics | [`week1.md`](week1/week1.md) |
| 2 | Object-detection fundamentals, single-stage detectors, YOLOv5 architecture and variants | [`week2.md`](week2/week2.md) |
| 3 | MOT17 dataset, annotation conversion to YOLO format, training YOLOv5s / YOLOv5m, layer freezing | [`week3.md`](week3/week3.md) |
| 4 | Tracking-by-detection with DeepSORT, trajectory extraction, final pipeline | [`week4.md`](week4/week4.md) |

## Repo layout

```
object-detection-by-yolov5
├── week1/ … week3/           weekly notes
└── week4/
    ├── week4.md
    ├── yolov5final.ipynb     detector training and evaluation
    ├── object_tracking.ipynb YOLOv5 + DeepSORT tracking
    ├── results_12/           training run: metrics, plots, weights (best.pt, last.pt)
    └── videos_processed/     tracked output videos
```

## Run it

The notebooks were built for Google Colab with a GPU. Open them in Colab and run top to bottom; they install
[YOLOv5](https://github.com/ultralytics/yolov5) and `deep-sort-realtime` themselves. Locally:

```bash
pip install -r requirements.txt
git clone https://github.com/ultralytics/yolov5 && pip install -r yolov5/requirements.txt
```

The [MOT17](https://motchallenge.net/data/MOT17/) dataset must be downloaded separately and converted to YOLO format
(see Week 3).

## License

[MIT](LICENSE) for the code and notes in this repo. YOLOv5 itself is AGPL-3.0 and MOT17 has its own terms of use.
