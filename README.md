# Pedestrian Detection & Tracking with YOLOv5 + DeepSORT

![CI](https://github.com/Pankaj837/object-detection-by-yolov5/actions/workflows/ci.yml/badge.svg)
![Python](https://img.shields.io/badge/Python-3.10+-3776AB?logo=python&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-EE4C2C?logo=pytorch&logoColor=white)
![YOLOv5](https://img.shields.io/badge/YOLOv5-Ultralytics-00FFFF)
![OpenCV](https://img.shields.io/badge/OpenCV-5C3EE8?logo=opencv&logoColor=white)
![License](https://img.shields.io/badge/License-MIT-green)

A computer-vision project that goes from deep-learning foundations to an end-to-end **pedestrian detection and
multi-object tracking pipeline**: a YOLOv5 detector fine-tuned on **MOT17**, combined with **DeepSORT** to keep a
consistent ID on every person across video frames and extract their trajectories.

## Results

YOLOv5s fine-tuned on the MOT17 training sequences (FRCNN copy of each sequence: 5,316 frames, 112,297 pedestrian
boxes) for 10 epochs at 640 px, batch 16:

| Precision | Recall | mAP@0.5 | mAP@0.5:0.95 |
|:---:|:---:|:---:|:---:|
| 0.930 | 0.788 | **0.904** | **0.620** |

> These metrics are measured on the **same images the model was trained on**: the `data.yaml` used for training
> points its validation set at the training images, because no held-out split was made. They show how well the model
> fits MOT17-train, not how it generalises; see [Known limitations](#known-limitations).

Other runs recorded in [`yolov5final.ipynb`](week4/yolov5final.ipynb), evaluated the same way:

| Run | Precision | Recall | mAP@0.5 | mAP@0.5:0.95 |
|---|:---:|:---:|:---:|:---:|
| YOLOv5s, all layers trained, 10 epochs (`results_12`, the model used for tracking) | 0.930 | 0.788 | 0.904 | 0.620 |
| YOLOv5m, all layers trained, stopped during epoch 10 (last validation, after 9 epochs) | 0.938 | 0.831 | 0.927 | 0.677 |
| First 15 layers frozen, 10 epochs (`results_32`)* | 0.890 | 0.690 | 0.818 | 0.487 |

\* The notebook cell names `yolov5m.pt`, but the recorded output reports a 7.0 M-parameter model with 14.4 MB
weights (YOLOv5s size), so this run most likely started from YOLOv5s.

| Training curves | Validation predictions |
| :---: | :---: |
| ![results](week4/results_12/results.png) | ![predictions](week4/results_12/val_batch0_pred.jpg) |

PR, F1 and confusion-matrix plots, hyperparameters and per-epoch metrics are in
[`week4/results_12/`](week4/results_12/). Tracked output videos for two test videos of the
[CUHK Avenue dataset](https://www.cse.cuhk.edu.hk/leojia/projects/detectabnormal/dataset.html) are in
[`week4/videos_processed/`](week4/videos_processed/) (`.avi`, download to view). Tracking `01.avi` (1,439 frames,
640x360, 25 FPS) took about 14 minutes on a CPU-only Colab runtime.

## Pipeline

1. **Convert and train:** MOT17 ground truth (class 1, pedestrians) is converted to YOLO format and YOLOv5 is
   fine-tuned on it ([`week4/yolov5final.ipynb`](week4/yolov5final.ipynb))
2. **Detect and track:** on each video frame the fine-tuned YOLOv5s model (confidence 0.25, NMS IoU 0.45) finds
   pedestrians and DeepSORT (`deep-sort-realtime`, `max_age=30`) associates detections across frames using motion and
   appearance, giving each person a stable ID ([`week4/object_tracking.ipynb`](week4/object_tracking.ipynb))
3. **Visualise:** each confirmed track is drawn with its ID and the trajectory of its last 30 box centres. These
   trajectories are the starting point for motion or anomaly analysis, which is not implemented here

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

## Known limitations

- **No held-out evaluation.** Validation used the training images, so the detection metrics above are optimistic. A
  fair estimate needs a split by sequence (for example, hold out one or two of the seven MOT17-train sequences), not
  by frame, because neighbouring frames are near-duplicates.
- **Tracking is evaluated only visually.** No MOT metrics (MOTA, IDF1) are computed; the Avenue videos have no
  tracking ground truth. MOT17-train has, but it was used for training.
- **Label conversion** clips box centres and sizes to [0, 1] independently instead of clipping box corners, so boxes
  that extend past the frame edge are slightly distorted, and MOT17's "consider" flag (column 7) is not used.
- **Notebook state.** The outputs are from the original Colab runs and were kept as the record of the results. Some
  cells were edited afterwards (see the comments in the notebooks): the YOLOv5m run was interrupted, one empty cell
  still shows an old `detect.py` error, and the label-preview cells failed in the recorded run because of a syntax
  error and a wrong path that have since been fixed.

## Run it

The notebooks were built for Google Colab (`yolov5final.ipynb` on a T4 GPU) with data on Google Drive. Open them in
Colab and run top to bottom; they install [YOLOv5](https://github.com/ultralytics/yolov5) and `deep-sort-realtime`
themselves. The recorded runs used YOLOv5 `v7.0-457-g84ef1e59`, PyTorch 2.9 and `deep-sort-realtime` 1.3.2. Locally:

```bash
pip install -r requirements.txt
git clone https://github.com/ultralytics/yolov5 && pip install -r yolov5/requirements.txt
```

The [MOT17](https://motchallenge.net/data/MOT17/) dataset (and the Avenue videos for tracking) must be downloaded
separately; the notebook converts MOT17 to YOLO format. Paths point at `/content/drive/MyDrive/...` and need
adjusting outside Colab. CI runs `ruff check .` and validates the notebook format on every push.

## License

[MIT](LICENSE) for the code and notes in this repo. YOLOv5 itself is AGPL-3.0 and MOT17 has its own terms of use.
