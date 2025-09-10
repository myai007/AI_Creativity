from __future__ import annotations
import numpy as np

def risk_coverage(plaus: np.ndarray, labels: np.ndarray, tau: float):
    # toy risk = 1 - accuracy over items with P >= tau
    mask = plaus >= tau
    if mask.sum() == 0:
        return 1.0, 0.0
    acc = (labels[mask] == 1).mean()
    risk = 1 - acc
    coverage = mask.mean()
    return float(risk), float(coverage)

def ece(probs: np.ndarray, labels: np.ndarray, bins: int=10):
    # Expected Calibration Error
    edges = np.linspace(0,1,bins+1)
    ece = 0.0
    for i in range(bins):
        m = (probs >= edges[i]) & (probs < edges[i+1])
        if m.sum() == 0:
            continue
        e = np.abs(probs[m].mean() - labels[m].mean())
        ece += (m.mean()) * e
    return float(ece)
