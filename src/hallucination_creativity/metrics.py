from __future__ import annotations
import numpy as np
from sklearn.metrics import roc_auc_score
from itertools import combinations

def diversity(embeddings):
    # embeddings is a 2D numpy array
    if embeddings.shape[0] < 2:
        return 0.0
    dists = []
    for i,j in combinations(range(embeddings.shape[0]), 2):
        vi = embeddings[i]; vj = embeddings[j]
        # cosine distance
        num = (vi* vj).sum()
        den = (np.linalg.norm(vi)*np.linalg.norm(vj) + 1e-8)
        cos = num/den
        dists.append(1 - cos)
    return float(np.mean(dists))

def correctness_at_k(labels: np.ndarray, k: int=20):
    # labels are binary 1=correct; assume already top-k selected by CUS
    topk = labels[:k]
    return float(topk.mean())

def usefulness_at_k(scores: np.ndarray, k: int=20, thresh: float=0.8):
    topk = scores[:k]
    return float((topk >= thresh).mean())

def auroc(labels: np.ndarray, probs: np.ndarray):
    try:
        return float(roc_auc_score(labels, probs))
    except Exception:
        return float('nan')
