import cv2
import numpy as np


def draw_boxes(img_bgr: np.ndarray, boxes_xyxy, labels, color=(40, 200, 90), thickness=2) -> np.ndarray:
    """Draw labeled xyxy boxes on a copy of a BGR image."""
    out = img_bgr.copy()
    for (x1, y1, x2, y2), lbl in zip(boxes_xyxy, labels):
        p1, p2 = (int(round(x1)), int(round(y1))), (int(round(x2)), int(round(y2)))
        cv2.rectangle(out, p1, p2, color, thickness)
        cv2.putText(
            out,
            str(lbl),
            (p1[0], max(18, p1[1] - 6)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            color,
            2,
            cv2.LINE_AA,
        )
    return out


def build_gt_vs_pred_panel(
    img_bgr: np.ndarray,
    gt_boxes,
    gt_labels,
    pred_boxes,
    pred_labels,
    left_title: str = "GROUND TRUTH",
    right_title: str = "ONNX PREDICTION",
) -> np.ndarray:
    """Build a side-by-side GT (green) vs Prediction (orange) visual audit panel."""
    left = draw_boxes(img_bgr, gt_boxes, gt_labels, color=(40, 200, 90))
    right = draw_boxes(img_bgr, pred_boxes, pred_labels, color=(0, 140, 255))
    cv2.putText(left, left_title, (12, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (40, 200, 90), 2, cv2.LINE_AA)
    cv2.putText(right, right_title, (12, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 140, 255), 2, cv2.LINE_AA)
    return np.hstack([left, right])
