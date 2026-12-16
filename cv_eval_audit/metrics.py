import numpy as np


def compute_iou_matrix(boxes_a: np.ndarray, boxes_b: np.ndarray) -> np.ndarray:
    """Compute pairwise IoU matrix between two [N, 4] and [M, 4] xyxy box arrays."""
    a = np.asarray(boxes_a, dtype=np.float32)
    b = np.asarray(boxes_b, dtype=np.float32)
    if a.size == 0 or b.size == 0:
        return np.zeros((len(a), len(b)), dtype=np.float32)

    ix1 = np.maximum(a[:, None, 0], b[None, :, 0])
    iy1 = np.maximum(a[:, None, 1], b[None, :, 1])
    ix2 = np.minimum(a[:, None, 2], b[None, :, 2])
    iy2 = np.minimum(a[:, None, 3], b[None, :, 3])

    inter = np.maximum(0.0, ix2 - ix1) * np.maximum(0.0, iy2 - iy1)
    area_a = np.maximum(0.0, a[:, 2] - a[:, 0]) * np.maximum(0.0, a[:, 3] - a[:, 1])
    area_b = np.maximum(0.0, b[:, 2] - b[:, 0]) * np.maximum(0.0, b[:, 3] - b[:, 1])
    union = area_a[:, None] + area_b[None, :] - inter
    return np.where(union > 0.0, inter / union, 0.0).astype(np.float32)


def analyze_map_gap(map50: float, map50_95: float) -> dict:
    """Diagnose localization tightness from the mAP@50 vs mAP@50-95 gap (values in 0..100 or 0..1)."""
    scale = 100.0 if map50 <= 1.0 and map50_95 <= 1.0 else 1.0
    m50 = map50 * scale
    m95 = map50_95 * scale
    gap = round(m50 - m95, 2)
    if gap < 18.0:
        tier = "tight_localization"
    elif gap <= 30.0:
        tier = "moderate_boundary_uncertainty"
    else:
        tier = "severe_box_drift_or_tiny_targets"
    return {"map50": round(m50, 2), "map50_95": round(m95, 2), "gap_points": gap, "diagnosis": tier}
