from dataclasses import dataclass

import numpy as np
from scipy.special import expit


@dataclass(frozen=True)
class Classifier:
    mean: np.ndarray
    scale: np.ndarray
    weights: np.ndarray
    bias: float
    limits: dict[str, float]
    harmless_scores: np.ndarray

    @classmethod
    def from_json(cls, saved: dict) -> "Classifier":
        return cls(
            mean=np.array(saved["mean"]),
            scale=np.array(saved["scale"]),
            weights=np.array(saved["weights"]),
            bias=saved["bias"],
            limits={name: saved[name] for name in ("balanced", "strict")},
            harmless_scores=np.array(saved["harmless_scores"]),
        )

    def __call__(self, features: np.ndarray) -> np.ndarray:
        standardised = (features - self.mean) / self.scale
        return expit(standardised @ self.weights + self.bias)

    def limit(self, name: str, pieces: int = 1) -> float:
        if pieces <= 1:
            return self.limits[name]
        false_alarms = np.mean(self.harmless_scores > self.limits[name])
        return float(np.quantile(self.harmless_scores, (1 - false_alarms) ** (1 / pieces)))
