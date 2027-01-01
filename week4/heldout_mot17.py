"""Held-out evaluation of the detector and the tracker on MOT17.

The notebook validated YOLOv5s on its own training images. This script repeats its recipe (YOLOv5s, all layers,
10 epochs, 640 px, batch 16, the same label conversion) with 3-fold cross-validation over the seven MOT17-train
sequences, so every frame is scored by a detector that never saw that sequence. It then runs the DeepSORT pipeline of
object_tracking.ipynb on the held-out sequences and computes MOTA and IDF1.

    git clone https://github.com/ultralytics/yolov5 && git -C yolov5 checkout 84ef1e59
    python week4/heldout_mot17.py prepare --work DIR --zip MOT17.zip
    python week4/heldout_mot17.py train   --work DIR --yolov5 yolov5 --fold 0     # then folds 1 and 2
    python week4/heldout_mot17.py detect  --work DIR --yolov5 yolov5
    python week4/heldout_mot17.py track   --work DIR --yolov5 yolov5

Frames are stored at 640 px width, the size at which YOLOv5 trains and validates here (and the width of the videos the
notebook tracked).
"""
import argparse
import configparser
import json
import pathlib
import subprocess
import sys
import zipfile
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np

HERE = Path(__file__).resolve().parent
OUT = HERE / "heldout_results.json"
FOLDS = [["02", "11"], ["04", "13"], ["05", "09", "10"]]  # sequences held out in each fold
SEQUENCES = sorted(s for fold in FOLDS for s in fold)
# MOT17 classes that the benchmark ignores: a box on one of these is neither right nor wrong
IGNORED_CLASSES = {2, 7, 8, 12}  # person on vehicle, static person, distractor, reflection


def clip01(v):
    return max(0.0, min(1.0, v))


def read_gt(work, seq):
    """[frame, id, x, y, w, h, consider, class, visibility] rows, in pixels of the original frame."""
    return np.loadtxt(work / "gt" / f"{seq}.txt", delimiter=",", ndmin=2)


def yolo_label(x, y, w, h, width, height):
    """One pedestrian as a YOLO label line: class, centre, size as fractions of the frame (as in yolov5final.ipynb)."""
    cx, cy, bw, bh = map(clip01, ((x + w / 2) / width, (y + h / 2) / height, w / width, h / height))
    return f"0 {cx:.6f} {cy:.6f} {bw:.6f} {bh:.6f}\n"


def prepare(args):
    work = args.work
    archive = zipfile.ZipFile(args.zip)
    names = {n.split("train/")[-1]: n for n in archive.namelist() if "/train/" in n or n.startswith("train/")}
    (work / "gt").mkdir(parents=True, exist_ok=True)
    sizes = {}
    for seq in SEQUENCES:
        folder = f"MOT17-{seq}-FRCNN"
        info = configparser.ConfigParser()
        info.read_string(archive.read(names[f"{folder}/seqinfo.ini"]).decode())
        width, height = int(info["Sequence"]["imWidth"]), int(info["Sequence"]["imHeight"])
        length = int(info["Sequence"]["seqLength"])
        sizes[seq] = [width, height, length]
        gt = archive.read(names[f"{folder}/gt/gt.txt"])
        (work / "gt" / f"{seq}.txt").write_bytes(gt)
        images, labels = work / "images" / seq, work / "labels" / seq
        images.mkdir(parents=True, exist_ok=True)
        labels.mkdir(parents=True, exist_ok=True)

        lines = defaultdict(list)
        for frame, _, x, y, w, h, _, cls, _ in read_gt(work, seq):
            if int(cls) == 1:  # pedestrian
                lines[int(frame)].append(yolo_label(x, y, w, h, width, height))
        for frame, rows in lines.items():
            (labels / f"{frame:06d}.txt").write_text("".join(rows))

        def one(item, images=images):
            name, raw = item
            image = cv2.imdecode(np.frombuffer(raw, np.uint8), cv2.IMREAD_COLOR)
            scale = 640 / max(image.shape[:2])
            if scale < 1:
                size = (round(image.shape[1] * scale), round(image.shape[0] * scale))
                image = cv2.resize(image, size, interpolation=cv2.INTER_AREA)
            if not cv2.imwrite(str(images / name), image, [cv2.IMWRITE_JPEG_QUALITY, 95]):
                raise OSError(f"could not write {images / name}")

        frames = [f"{i:06d}.jpg" for i in range(1, length + 1)]
        with ThreadPoolExecutor(3) as pool:
            for lo in range(0, length, 30):
                batch = [(n, archive.read(names[f"{folder}/img1/{n}"])) for n in frames[lo:lo + 30]]
                list(pool.map(one, batch))
        print(seq, sizes[seq], sum(map(len, lines.values())), "boxes", flush=True)
    (work / "sizes.json").write_text(json.dumps(sizes))


def data_yaml(work, train, val):
    path = work / f"data_{'-'.join(val)}.yaml"
    path.write_text(json.dumps({"path": work.resolve().as_posix(), "train": [f"images/{s}" for s in train],
                                "val": [f"images/{s}" for s in val], "nc": 1, "names": ["pedestrian"]}))
    return path


def weights(work, fold):
    return work / "runs" / f"fold{fold}" / "weights" / "last.pt"


def train(args):
    held_out = FOLDS[args.fold]
    data = data_yaml(args.work, [s for s in SEQUENCES if s not in held_out], held_out)
    last = weights(args.work, args.fold)
    command = [sys.executable, "train.py"]
    if last.exists():
        command += ["--resume", str(last.resolve())]
    else:
        # --noval: the held-out sequences are scored only after the last epoch, and last.pt is used, so nothing is
        # chosen on them
        command += ["--data", str(data.resolve()), "--weights", "yolov5s.pt", "--img", "640", "--epochs", "10",
                    "--batch-size", "16", "--workers", str(args.workers), "--noval", "--noplots", "--exist-ok",
                    "--project", str((args.work / "runs").resolve()), "--name", f"fold{args.fold}"]
    return subprocess.run(command, cwd=args.yolov5).returncode


def save(key, value):
    results = json.loads(OUT.read_text()) if OUT.exists() else {}
    results[key] = value
    OUT.write_text(json.dumps(results, indent=2) + "\n")


def validate(args, model, sequences):
    sys.path.insert(0, str(args.yolov5.resolve()))
    import val

    data = data_yaml(args.work, sequences, sequences)
    (p, r, map50, map95, *_), _, _ = val.run(data=str(data), weights=str(model), batch_size=16, imgsz=640, device="0",
                                              workers=0, plots=False, save_json=False, project=args.work / "val",
                                              exist_ok=True)
    return {"precision": round(float(p), 3), "recall": round(float(r), 3), "map50": round(float(map50), 3),
            "map50_95": round(float(map95), 3)}


def detect(args):
    submitted = HERE / "results_12" / "weights" / "best.pt"
    if sys.platform == "win32":  # the submitted checkpoint was saved on Linux and contains a PosixPath
        pathlib.PosixPath = pathlib.WindowsPath
    result = {"held_out": {}, "submitted_model_same_sequences": {}, "training_sequences": {}}
    for fold, held_out in enumerate(FOLDS):
        model = weights(args.work, fold)
        for seq in held_out:
            result["held_out"][seq] = validate(args, model, [seq])
            result["submitted_model_same_sequences"][seq] = validate(args, submitted, [seq])
        result["training_sequences"][f"fold{fold}"] = validate(args, model, [s for s in SEQUENCES if s not in held_out])
        result[f"fold{fold}_held_out"] = validate(args, model, held_out)
    save("detection", result)
    print(json.dumps(result, indent=2))


def iou_matrix(a, b):
    """a, b: n x 4 and m x 4 boxes as x, y, w, h."""
    x1 = np.maximum(a[:, None, 0], b[None, :, 0])
    y1 = np.maximum(a[:, None, 1], b[None, :, 1])
    x2 = np.minimum(a[:, None, 0] + a[:, None, 2], b[None, :, 0] + b[None, :, 2])
    y2 = np.minimum(a[:, None, 1] + a[:, None, 3], b[None, :, 1] + b[None, :, 3])
    inter = np.clip(x2 - x1, 0, None) * np.clip(y2 - y1, 0, None)
    return inter / (a[:, None, 2] * a[:, None, 3] + b[None, :, 2] * b[None, :, 3] - inter + 1e-9)


def score_tracks(gt, tracks):
    """CLEAR-MOT and identity metrics at IoU 0.5, following the MOT17 rules for ignored classes.

    gt: rows of read_gt; tracks: {frame: (ids, boxes)} in the same pixels.
    """
    import motmetrics as mm
    from scipy.optimize import linear_sum_assignment

    acc = mm.MOTAccumulator(auto_id=True)
    for frame in range(1, int(gt[:, 0].max()) + 1):
        rows = gt[gt[:, 0] == frame]
        ids, boxes = tracks.get(frame, ([], np.zeros((0, 4))))
        ids, boxes = np.asarray(ids), np.asarray(boxes, dtype=float).reshape(-1, 4)
        if len(rows) and len(ids):
            overlap = iou_matrix(rows[:, 2:6], boxes)
            g, t = linear_sum_assignment(np.where(overlap >= 0.5, -overlap, 0.0))
            ignore = [j for i, j in zip(g, t, strict=True)
                      if overlap[i, j] >= 0.5 and int(rows[i, 7]) in IGNORED_CLASSES]
            keep = np.setdiff1d(np.arange(len(ids)), ignore)
            ids, boxes = ids[keep], boxes[keep]
        people = rows[(rows[:, 7] == 1) & (rows[:, 6] == 1)]
        distance = np.zeros((len(people), len(ids)))
        if distance.size:
            distance = 1 - iou_matrix(people[:, 2:6], boxes)
        distance = np.where(distance <= 0.5, distance, np.nan)
        acc.update(people[:, 1].astype(int).tolist(), [int(i) for i in ids], distance)
    return acc


def track(args):
    import motmetrics as mm
    import torch
    from deep_sort_realtime.deepsort_tracker import DeepSort

    sizes = json.loads((args.work / "sizes.json").read_text())
    # (channel order given to the detector, whether tracks without a detection in this frame are reported)
    variants = {"as_in_notebook": ("bgr", True), "rgb_input": ("rgb", True), "rgb_input_updated_only": ("rgb", False)}
    accumulators = {v: {} for v in variants}
    for fold, held_out in enumerate(FOLDS):
        model = torch.hub.load(str(args.yolov5), "custom", path=str(weights(args.work, fold)), source="local",
                               verbose=False)
        model.conf, model.iou = 0.25, 0.45
        for seq in held_out:
            width = sizes[seq][0]
            trackers = {order: DeepSort(max_age=30) for order in ("bgr", "rgb")}
            tracks = {v: {} for v in variants}
            for path in sorted((args.work / "images" / seq).glob("*.jpg")):
                frame = cv2.imread(str(path))
                scale = width / frame.shape[1]
                for order, tracker in trackers.items():
                    found = model(frame if order == "bgr" else frame[:, :, ::-1]).xyxy[0].cpu().numpy()
                    boxes = [([x1, y1, x2 - x1, y2 - y1], conf) for x1, y1, x2, y2, conf, _ in found]
                    current = [t for t in tracker.update_tracks(boxes, frame=frame) if t.is_confirmed()]
                    for name, (want, coasting) in variants.items():
                        if want == order:
                            shown = [t for t in current if coasting or t.time_since_update == 0]
                            tracks[name][int(path.stem)] = ([int(t.track_id) for t in shown],
                                                            [np.asarray(t.to_ltwh()) * scale for t in shown])
            for name in variants:
                accumulators[name][seq] = score_tracks(read_gt(args.work, seq), tracks[name])
            print("tracked", seq, flush=True)
    metrics = ["mota", "idf1", "precision", "recall", "num_switches", "num_objects"]
    result = {}
    for name, by_seq in accumulators.items():
        summary = mm.metrics.create().compute_many(list(by_seq.values()), names=list(by_seq), metrics=metrics,
                                                   generate_overall=True)
        result[name] = {row: {m: round(float(summary.loc[row, m]), 3) for m in metrics} for row in summary.index}
    save("tracking", result)
    print(json.dumps({k: v["OVERALL"] for k, v in result.items()}, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("command", choices=["prepare", "train", "detect", "track"])
    parser.add_argument("--work", type=Path, required=True)
    parser.add_argument("--zip", type=Path)
    parser.add_argument("--yolov5", type=Path, default=Path("yolov5"))
    parser.add_argument("--fold", type=int, default=0, choices=range(len(FOLDS)))
    parser.add_argument("--workers", type=int, default=2)
    args = parser.parse_args()
    sys.exit({"prepare": prepare, "train": train, "detect": detect, "track": track}[args.command](args))
