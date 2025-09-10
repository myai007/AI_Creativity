from __future__ import annotations
import numpy as np

class AdaptiveController:
    def __init__(self, alpha_init: float=0.5, step: float=0.1, alpha_min: float=0.1, alpha_max: float=0.9):
        self.alpha = alpha_init
        self.step = step
        self.alpha_min = alpha_min
        self.alpha_max = alpha_max

    def update(self, uncertainty: float, n: float, p: float, tau_n: float=0.3, tau_p: float=0.5):
        # If uncertainty high -> decrease alpha (more grounding)
        if uncertainty > 0.6:
            self.alpha = max(self.alpha_min, self.alpha - self.step)
        # If novelty low but plausibility high -> increase alpha
        elif n < tau_n and p > tau_p:
            self.alpha = min(self.alpha_max, self.alpha + self.step)
        return self.alpha
