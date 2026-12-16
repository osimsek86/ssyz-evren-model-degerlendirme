"""EVREN Computer Vision Evaluation, Threshold Calibration & ONNX Visual Audit Toolkit."""
from .calibration import calibrate_conf_threshold
from .metrics import compute_iou_matrix, analyze_map_gap
from .visual_audit import draw_boxes, build_gt_vs_pred_panel

__all__ = [
    "calibrate_conf_threshold",
    "compute_iou_matrix",
    "analyze_map_gap",
    "draw_boxes",
    "build_gt_vs_pred_panel",
]
