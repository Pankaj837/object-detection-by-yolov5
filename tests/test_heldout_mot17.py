"""Tests for the held-out MOT17 evaluation, and a check that the README quotes the saved results."""
import json
import sys
from pathlib import Path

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


def test_boxes_on_ignored_classes_do_not_count():
    gt = [[1, 1, 0, 0, 20, 40, 1, 1, 1], [1, 2, 200, 0, 20, 40, 0, 7, 1]]  # class 7: a static person
    s = summary(gt, {1: ([1, 2], [[0, 0, 20, 40], [200, 0, 20, 40]])})
    assert s["num_false_positives"] == 0 and s["mota"] == 1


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
