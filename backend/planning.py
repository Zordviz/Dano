import math

import numpy as np


def split(total, values):
    w = np.asarray(values, float).clip(min=0)
    if not len(w):
        return []
    if w.sum() == 0:
        w = np.ones(len(w))
    v = total * w / w.sum()
    a = np.floor(v).astype(int)
    for i in np.argsort(-(v - a), kind="stable")[: total - int(a.sum())]:
        a[i] += 1
    return a.tolist()


def staffing(n, h, u, t):
    return math.floor(n * h * 60 * u / t)


def distribute(expected, cap, flex):
    slots = split(cap * len(expected), expected) if flex else [cap] * len(expected)
    return [(v, k, max(0, v - k)) for v, k in zip(expected, slots)]


def bounded(total, weights, low, high):
    """Proportional apportionment under box constraints, largest remainders."""
    w = np.maximum(np.asarray(weights, float), 0)
    if (
        not np.isfinite(w).all()
        or not len(w)
        or not len(w) * low <= total <= len(w) * high
    ):
        raise ValueError(
            "Невозможно распределить бюджет при заданных дневных ограничениях."
        )
    if total == len(w) * low:
        return [low] * len(w)
    if total == len(w) * high:
        return [high] * len(w)
    w = np.where(w == 0, 1e-9, w)
    lo = 0
    hi = high / min(w)
    for _ in range(75):
        mid = (lo + hi) / 2
        if np.clip(w * mid, low, high).sum() < total:
            lo = mid
        else:
            hi = mid
    target = np.clip(w * lo, low, high)
    a = np.floor(target).astype(int)
    for j in np.argsort(-(target - a), kind="stable"):
        if a.sum() == total:
            break
        if a[j] < high:
            a[j] += 1
    assert a.sum() == total and min(a) >= low and max(a) <= high
    return a.tolist()
