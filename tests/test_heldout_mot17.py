"""Tests for the held-out MOT17 evaluation, and a check that the README quotes the saved results."""
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "week4"))
import heldout_mot17 as h  # noqa: E402

RESULTS = json.loads(h.OUT.read_text())


def test_every_sequence_is_held_out_once():
    assert h.SEQUENCES == ["02", "04", "05", "09", "10", "11", "13"]


def test_iou():
    a = np.array([[0.0, 0, 10, 10]])
    b = np.array([[0.0, 0, 10, 10], [5, 0, 10, 10], [20, 20, 5, 5]])
    np.testing.assert_allclose(h.iou_matrix(a, b), [[1, 1 / 3, 0]], atol=1e-6)


def summary(gt, tracks):
    mm = pytest.importorskip("motmetrics")
    acc = h.score_tracks(np.array(gt, dtype=float), tracks)
    row = mm.metrics.create().compute(acc, metrics=["mota", "num_switches", "num_false_positives", "num_misses"])
    return row.iloc[0]


def test_tracking_scores():
    # columns: frame, id, x, y, w, h, consider, class, visibility
    gt = [[f, 1, 10 * f, 0, 20, 40, 1, 1, 1] for f in range(1, 5)]
    box = {f: [[10 * f, 0, 20, 40]] for f in range(1, 5)}
    perfect = summary(gt, {f: ([7], b) for f, b in box.items()})
    assert perfect["mota"] == 1 and perfect["num_switches"] == 0
    switched = summary(gt, {f: ([7 if f < 3 else 8], b) for f, b in box.items()})
    assert switched["num_switches"] == 1
    ghost = summary(gt, {f: ([7, 9], [*b, [500, 500, 20, 40]]) for f, b in box.items()})
    assert ghost["num_false_positives"] == 4 and ghost["mota"] == 0
    assert summary(gt, {})["num_misses"] == 4


@pytest.mark.parametrize("shift, hit", [(6, True), (7, False)])  # IoU 0.54 and 0.48
def test_a_match_needs_iou_half(shift, hit):
    s = summary([[1, 1, 0, 0, 20, 40, 1, 1, 1]], {1: ([1], [[shift, 0, 20, 40]])})
    assert s["num_misses"] == s["num_false_positives"] == (0 if hit else 1)


@pytest.mark.parametrize("cls, false_positives", [(2, 0), (7, 0), (8, 0), (12, 0), (3, 1)])
def test_boxes_on_ignored_classes_do_not_count(cls, false_positives):
    gt = [[1, 1, 0, 0, 20, 40, 1, 1, 1], [1, 2, 200, 0, 20, 40, 0, cls, 1]]
    s = summary(gt, {1: ([1, 2], [[0, 0, 20, 40], [200, 0, 20, 40]])})
    assert s["num_false_positives"] == false_positives and s["num_misses"] == 0


def test_only_pedestrians_are_people_to_find():
    gt = [[1, 1, 0, 0, 20, 40, 1, 1, 1], [1, 2, 200, 0, 20, 40, 1, 3, 1]]  # class 3: a car, marked "consider"
    assert summary(gt, {1: ([1], [[0, 0, 20, 40]])})["num_misses"] == 0


def test_poor_overlap_with_an_ignored_box_still_counts():
    gt = [[1, 1, 0, 0, 20, 40, 1, 1, 1], [1, 2, 200, 0, 20, 40, 0, 7, 1]]
    assert summary(gt, {1: ([1, 2], [[0, 0, 20, 40], [215, 0, 20, 40]])})["num_false_positives"] == 1


@pytest.mark.parametrize("fold", range(len(h.FOLDS)))
def test_training_never_sees_the_held_out_sequences(tmp_path, monkeypatch, fold):
    seen = {}
    monkeypatch.setattr(h.subprocess, "run", lambda cmd, cwd: seen.update(cmd=cmd) or SimpleNamespace(returncode=0))
    h.train(SimpleNamespace(work=tmp_path, fold=fold, workers=0, yolov5=tmp_path))
    data = json.loads(Path(seen["cmd"][seen["cmd"].index("--data") + 1]).read_text())
    assert data["val"] == [f"images/{s}" for s in h.FOLDS[fold]]
    assert sorted(data["train"] + data["val"]) == [f"images/{s}" for s in h.SEQUENCES]
    assert "--noval" in seen["cmd"] and h.weights(tmp_path, fold).name == "last.pt"


def test_detection_scores_each_sequence_with_the_model_that_never_saw_it(tmp_path, monkeypatch):
    calls, saved = [], {}
    monkeypatch.setattr(h, "validate", lambda args, model, seqs: calls.append((model, seqs)) or (model, seqs))
    monkeypatch.setattr(h, "save", lambda key, value: saved.update(value))
    monkeypatch.setattr(h.json, "dumps", lambda *a, **k: "")
    monkeypatch.setattr(h.pathlib, "PosixPath", h.pathlib.PosixPath)  # detect() replaces it on Windows
    h.detect(SimpleNamespace(work=tmp_path))
    for fold, held_out in enumerate(h.FOLDS):
        for seq in held_out:
            assert saved["held_out"][seq] == (h.weights(tmp_path, fold), [seq])
        assert saved[f"fold{fold}_held_out"] == (h.weights(tmp_path, fold), held_out)


def test_yolo_label():
    assert h.yolo_label(100, 50, 200, 100, 1000, 500) == "0 0.200000 0.200000 0.200000 0.200000\n"
    assert h.yolo_label(-300, 0, 200, 500, 1000, 500) == "0 0.000000 0.500000 0.200000 1.000000\n"  # centre clipped


def test_readme_quotes_the_saved_results():
    readme = (ROOT / "README.md").read_text(encoding="utf-8")
    detection, tracking = RESULTS["detection"], RESULTS["tracking"]
    keys = ("precision", "recall", "map50", "map50_95")
    for i, fold in enumerate(h.FOLDS):
        cells = " | ".join(f"{detection[f'fold{i}_held_out'][k]:.3f}" for k in keys)
        assert f"| {', '.join(fold)} | {cells} |" in readme
    for variant in ("as_in_notebook", "rgb_input", "rgb_input_updated_only"):
        t = tracking[variant]["OVERALL"]
        assert (f"| {t['mota']:.3f} | {t['idf1']:.3f} | {t['precision']:.3f} | {t['recall']:.3f} | "
                f"{t['num_switches']:.0f} |") in readme
    sequences = [s for fold in h.FOLDS for s in fold]
    last = tracking["rgb_input_updated_only"]
    map50, mota = (sum(r[s][k] for s in sequences) / 7 for r, k in ((detection["held_out"], "map50"), (last, "mota")))
    assert f"reach mAP@0.5 {map50:.2f} (mean of seven videos)" in readme
    assert f"MOTA {last['OVERALL']['mota']:.2f} (all boxes together; {mota:.2f} as a mean over the videos)" in readme
    submitted = sum(detection["submitted_model_same_sequences"][s]["map50"] for s in sequences) / 7
    assert f"averages {submitted:.2f} on" in readme
    boxes = {s: last[s]["num_objects"] for s in sequences}
    found = sum(detection["held_out"][s]["recall"] * boxes[s] for s in sequences) / sum(boxes.values())
    assert f"find about {found:.0%} of the labelled people" in readme
