import math

import numpy as np


def point_metrics(truth, prediction):
    error = np.asarray(prediction, dtype=np.float64) - truth
    return {
        "RMSE": float(np.sqrt(np.mean(error ** 2))),
        "MAE": float(np.mean(np.abs(error))),
        "MaxAE": float(np.max(np.abs(error))),
    }


def interval_metrics(truth, predictions, groups, dataset, seed):
    lower, upper = np.quantile(np.stack(predictions), [0.025, 0.975], axis=0)
    if dataset == "RVD":
        names = np.unique(groups)
        np.random.default_rng(seed).shuffle(names)
        calibration = np.isin(groups, names[:len(names) // 2])
    else:
        calibration = (np.arange(len(truth)) // 15) % 2 == 0
    evaluation = ~calibration
    if not calibration.any() or not evaluation.any():
        raise ValueError("Interval evaluation requires separate calibration and evaluation samples.")
    y_cal = truth[calibration]
    scores = np.maximum(np.maximum(lower[calibration] - y_cal, y_cal - upper[calibration]), 0)
    rank = min(len(scores), math.ceil((len(scores) + 1) * 0.95))
    q = float(np.partition(scores, rank - 1)[rank - 1])
    lower, upper = lower - q, upper + q
    lo, hi, y = lower[evaluation], upper[evaluation], truth[evaluation]
    width = hi - lo
    penalty = 40 * (np.maximum(lo - y, 0) + np.maximum(y - hi, 0))
    return {
        "MIS95": float(np.mean(width + penalty)),
        "Coverage95": float(np.mean((lo <= y) & (y <= hi))),
        "MeanIntervalHalfWidth95": float(np.mean(width / 2)),
    }, lower, upper, calibration


def monotone_decreasing(prediction):
    levels, counts = [], []
    for value in prediction:
        levels.append(float(value))
        counts.append(1)
        while len(levels) >= 2 and levels[-2] < levels[-1]:
            count = counts[-2] + counts[-1]
            mean = (levels[-2] * counts[-2] + levels[-1] * counts[-1]) / count
            levels[-2:] = [mean]
            counts[-2:] = [count]
    return np.repeat(levels, counts).astype(np.float32)
