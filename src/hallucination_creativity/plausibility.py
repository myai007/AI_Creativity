from __future__ import annotations
import re, numpy as np
from typing import List

def _sigmoid(x): 
    return 1/(1+np.exp(-x))

def plausibility_scores(domain: str, candidates: List[str]) -> np.ndarray:
    # Simple rule-based features for demo
    scores = []
    for c in candidates:
        length = len(c)
        has_numbers = bool(re.search(r'\d', c))
        has_modal = any(w in c.lower() for w in ['conjecture','hypothesis','there exists','we posit','we argue'])
        # toy score
        x = 0.002*length + (0.5 if has_numbers else 0) + (0.3 if has_modal else 0)
        # domain adjustments
        if domain == 'math' and 'prime' in c.lower():
            x += 0.2
        if domain == 'biomed' and any(t in c.lower() for t in ['pathway','regulate','response']):
            x += 0.2
        scores.append(float(_sigmoid(x-2.5)))  # calibrate into [0,1]
    return np.array(scores)
