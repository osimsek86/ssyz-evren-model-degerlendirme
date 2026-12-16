import numpy as np
from cv_eval_audit import calibrate_conf_threshold, compute_iou_matrix, analyze_map_gap, build_gt_vs_pred_panel


def test_iou_matrix_exact_and_disjoint():
    a = np.array([[0, 0, 10, 10], [20, 20, 30, 30]], dtype=np.float32)
    b = np.array([[0, 0, 10, 10], [5, 0, 15, 10]], dtype=np.float32)
    iou = compute_iou_matrix(a, b)
    assert iou.shape == (2, 2)
    assert abs(iou[0, 0] - 1.0) < 1e-5
    assert abs(iou[0, 1] - (50.0 / 150.0)) < 1e-5
    assert iou[1, 0] == 0.0


def test_calibrate_conf_threshold_optimal_and_recall_guard():
    scores = np.array([0.92, 0.85, 0.72, 0.55, 0.38, 0.35, 0.31, 0.22, 0.12])
    tp = np.array([True, True, True, True, False, False, False, True, False])
    res_f1 = calibrate_conf_threshold(scores, tp, total_gt=5, min_recall=0.0)
    assert 0.38 <= res_f1["conf"] <= 0.55
    assert res_f1["f1"] > 0.85

    res_rec = calibrate_conf_threshold(scores, tp, total_gt=5, min_recall=0.95)
    assert res_rec["recall"] == 1.0
    assert res_rec["conf"] <= 0.22


def test_analyze_map_gap_tiers():
    assert analyze_map_gap(0.8766, 0.7405)["diagnosis"] == "tight_localization"
    assert analyze_map_gap(81.17, 56.80)["diagnosis"] == "moderate_boundary_uncertainty"
    assert analyze_map_gap(66.26, 28.41)["diagnosis"] == "severe_box_drift_or_tiny_targets"


def test_build_gt_vs_pred_panel_shape():
    img = np.zeros((120, 160, 3), dtype=np.uint8)
    panel = build_gt_vs_pred_panel(
        img,
        gt_boxes=[[10, 10, 50, 50]],
        gt_labels=["cell"],
        pred_boxes=[[12, 12, 52, 52]],
        pred_labels=["cell 0.91"],
    )
    assert panel.shape == (120, 320, 3)
