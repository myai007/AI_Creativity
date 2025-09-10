from __future__ import annotations
from typing import List, Tuple
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_distances

class NoveltyScorer:
    def __init__(self, background_texts: List[str]):
        self.vectorizer = TfidfVectorizer(min_df=1, max_df=0.9)
        self.bg_mat = self.vectorizer.fit_transform(background_texts)
        self.bg_mean = self.bg_mat.mean(axis=0)
        self.seen = set()

    def score(self, candidates: List[str], lam: float=0.6) -> Tuple[np.ndarray, np.ndarray]:
        X = self.vectorizer.transform(candidates)
        # cosine distance to background mean embedding
        d = cosine_distances(X, self.bg_mean).ravel()
        uniq = np.array([1.0 if c not in self.seen else 0.0 for c in candidates], dtype=float)
        # update seen
        for c in candidates:
            self.seen.add(c)
        N = lam * d + (1 - lam) * uniq
        return N, d
