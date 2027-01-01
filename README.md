# Pedestrian Detection & Tracking with YOLOv5 + DeepSORT

![CI](https://github.com/Pankaj837/object-detection-by-yolov5/actions/workflows/ci.yml/badge.svg)
![Python](https://img.shields.io/badge/Python-3.10+-3776AB?logo=python&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-EE4C2C?logo=pytorch&logoColor=white)
![YOLOv5](https://img.shields.io/badge/YOLOv5-Ultralytics-00FFFF)
![OpenCV](https://img.shields.io/badge/OpenCV-5C3EE8?logo=opencv&logoColor=white)
![License](https://img.shields.io/badge/License-MIT-green)

A computer-vision project that goes from deep-learning foundations to an end-to-end **pedestrian detection and
multi-object tracking pipeline**: a YOLOv5 detector fine-tuned on **MOT17**, combined with **DeepSORT** to
follow each person across video frames and extract their trajectories.

## Results

**On videos they have never seen, detectors trained with the same recipe reach mAP@0.5 0.60 (mean of seven videos), and the
tracker reaches MOTA 0.30 (all boxes together; 0.35 as a mean over the videos).** The original project only measured on
its training images, which gives mAP@0.5 0.90; both are reported below.

### Detection on unseen videos

[`week4/heldout_mot17.py`](week4/heldout_mot17.py) repeats the training recipe (YOLOv5s, 10 epochs, 640 px, batch 16) three
times, each time leaving out some of the seven MOT17 training sequences and scoring only those:

| Sequences left out | Precision | Recall | mAP@0.5 | mAP@0.5:0.95 |
|:---|:---:|:---:|:---:|:---:|
| 02, 11 | 0.756 | 0.441 | 0.544 | 0.324 |
| 04, 13 | 0.733 | 0.404 | 0.495 | 0.260 |
| 05, 09, 10 | 0.878 | 0.580 | 0.696 | 0.394 |

Averaged over the seven sequences, mAP@0.5 is 0.60. The original model, which was trained on all seven, averages 0.88 on
the same videos. Results differ a lot between scenes, from 0.30 (sequence 13, filmed from a bus) to 0.82 (sequence 09).

Precision and recall are at the confidence with the best F1 on those same images; mAP uses all confidences. These are plain
YOLOv5 scores, not the MOT17 detection benchmark: every labelled pedestrian counts, even fully hidden ones, and a detection
on a person MOT17 ignores (standing still, or on a vehicle) counts as an error. The tracking table below does apply the
ignore rule.

### Tracking on unseen videos

The same three detectors with the notebook's DeepSORT settings, scored against the MOT17 ground truth (all seven
sequences together, 112,297 boxes, IoU 0.5):

| Version | MOTA | IDF1 | Precision | Recall | ID switches |
|:---|:---:|:---:|:---:|:---:|:---:|
| Notebook as recorded | 0.048 | 0.336 | 0.531 | 0.475 | 879 |
| Detector input in RGB instead of BGR | 0.066 | 0.358 | 0.540 | 0.502 | 969 |
| RGB, and lost tracks hidden (the notebook now) | 0.304 | 0.405 | 0.770 | 0.443 | 769 |

The test exposed two mistakes in the original notebook, both now fixed in it. OpenCV frames were passed to the detector with
red and blue swapped, which cost little. The larger one: after losing a person, DeepSORT keeps predicting their position for
up to 30 frames, and the notebook drew those guesses as if they were detections. 46% of the drawn boxes were wrong; hiding
the guesses removes about two thirds of the wrong boxes, at the cost of some correct ones (recall 0.502 to 0.443). This
second fix was found and scored on the same seven videos, so 0.304 may be slightly optimistic. The videos in `videos_processed/` were made before these fixes.

### Original run, measured on its own training images

YOLOv5s fine-tuned on the MOT17 training sequences (FRCNN copy of each sequence: 5,316 frames, 112,297 pedestrian
boxes) for 10 epochs at 640 px, batch 16:

| Precision | Recall | mAP@0.5 | mAP@0.5:0.95 |
|:---:|:---:|:---:|:---:|
| 0.930 | 0.788 | **0.904** | **0.620** |

> These metrics are measured on the **same images the model was trained on**: the `data.yaml` used for training
> points its validation set at the training images, because no held-out split was made. They show how well the model
> fits MOT17-train, not how it generalises; the tables above do that.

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
   appearance (from the package's default ImageNet MobileNetV2, not a person re-identification model), giving each person an ID ([`week4/object_tracking.ipynb`](week4/object_tracking.ipynb))
3. **Visualise:** each confirmed track is drawn with its ID and the trajectory of its last 30 box centres. These
   trajectories are the starting point for motion or anomaly analysis, which is not implemented here

## Weekly progress

| Week | Topics | Notes |
|---|---|---|
| 1 | Object-detection basics, the YOLO idea, the YOLOv5 framework | [`week1.md`](week1/week1.md) |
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
    ├── heldout_mot17.py      evaluation on unseen MOT17 sequences (results in heldout_results.json)
    ├── results_12/           training run "results_1" (YOLOv5 added the 2 because the folder existed): metrics, plots, weights (best.pt, last.pt)
    └── videos_processed/     tracked output videos
```

## Known limitations

- **No untuned baseline.** YOLOv5s already detects people before any fine-tuning, and it was not scored on the same
  videos, so these results do not show how much the fine-tuning helped.
- **Weak on new scenes.** The held-out detectors, trained on four or five videos each, drop from mAP@0.5 0.86-0.93 on their
  training videos to 0.50-0.70 on unseen ones, and find about 46% of the labelled people. Not all misses are the detector's
  fault: 9% of the labelled boxes are fully hidden (29% in sequence 02), and NMS removes some people who overlap. IDs are
  not stable either (IDF1 0.405). More varied training videos are the first thing to try; this was not tested.
- **Hidden and ignored people in training.** Fully hidden people are taught as positives, and people MOT17 ignores are
  taught as background.
- **One run per split.** Each held-out detector was trained once, on frames stored at 640 px width. The Avenue videos have no
  tracking ground truth, so results on them are judged only by eye.
- **Label conversion** clips box centres and sizes to [0, 1] instead of clipping box corners. This changes 5.5% of the boxes,
  mainly people whose centre is outside the frame, and for about a fifth of those the visible part is badly wrong (IoU
  below 0.5). MOT17's "consider" flag (column 7) is not read, which changes nothing: it is set for every pedestrian box.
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
adjusting outside Colab. The commands for the held-out evaluation are at the top of `week4/heldout_mot17.py`; it took about
40 minutes on a laptop RTX 3050. CI runs `ruff check .`, the tests, and validates the notebook format on every push.

## License

[MIT](LICENSE) for the code and notes in this repo. YOLOv5 itself is AGPL-3.0 and MOT17 has its own terms of use.
