import numpy as np


def calibrate_conf_threshold(
    pred_scores: np.ndarray,
    is_true_positive: np.ndarray,
    total_gt: int,
    min_recall: float = 0.0,
    grid_steps: int = 86,
) -> dict:
    """Find the F1-optimal (or min_recall-constrained) confidence threshold on validation predictions."""
    pred_scores = np.asarray(pred_scores, dtype=np.float32)
    is_true_positive = np.asarray(is_true_positive, dtype=bool)
    best = {"conf": 0.25, "precision": 0.0, "recall": 0.0, "f1": 0.0, "tp": 0, "fp": 0, "fn": int(total_gt)}
    if total_gt <= 0 or len(pred_scores) == 0:
        return best

    for thr in np.linspace(0.05, 0.90, grid_steps):
        mask = pred_scores >= thr
        tp = int(is_true_positive[mask].sum())
        fp = int((~is_true_positive[mask]).sum())
        fn = max(0, int(total_gt) - tp)

        prec = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        rec = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        f1 = (2.0 * prec * rec / (prec + rec)) if (prec + rec) > 0 else 0.0

        if rec >= min_recall and f1 > best["f1"]:
            best = {
                "conf": round(float(thr), 2),
                "precision": round(prec, 4),
                "recall": round(rec, 4),
                "f1": round(f1, 4),
                "tp": tp,
                "fp": fp,
                "fn": fn,
            }
    return best
