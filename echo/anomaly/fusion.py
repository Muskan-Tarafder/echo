import json
from pathlib import Path

import numpy as np


def sigmoid(values: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(values, -30, 30)))


class LogisticFusion:
    def __init__(self, l2: float = 1.0, steps: int = 50) -> None:
        self.l2 = l2
        self.steps = steps
        self.mean = np.zeros(0)
        self.scale = np.ones(0)
        self.weights = np.zeros(0)
        self.bias = 0.0

    def fit(self, features: np.ndarray, labels: np.ndarray) -> "LogisticFusion":
        self.mean = features.mean(axis=0)
        self.scale = features.std(axis=0) + 1e-8
        x = np.hstack(
            [(features - self.mean) / self.scale, np.ones((len(features), 1))]
        )
        w = np.zeros(x.shape[1])
        penalty = self.l2 * np.eye(x.shape[1])
        penalty[-1, -1] = 0.0
        for _ in range(self.steps):
            p = sigmoid(x @ w)
            gradient = x.T @ (p - labels) + penalty @ w
            hessian = (x.T * (p * (1 - p))) @ x + penalty + 1e-6 * np.eye(len(w))
            w = w - np.linalg.solve(hessian, gradient)
        self.weights, self.bias = w[:-1], float(w[-1])
        return self

    def predict(self, features: np.ndarray) -> np.ndarray:
        x = (np.atleast_2d(features) - self.mean) / self.scale
        return sigmoid(x @ self.weights + self.bias)

    def to_dict(self) -> dict:
        return {
            "mean": self.mean.tolist(),
            "scale": self.scale.tolist(),
            "weights": self.weights.tolist(),
            "bias": self.bias,
        }

    @classmethod
    def from_dict(cls, data: dict) -> "LogisticFusion":
        model = cls()
        model.mean = np.array(data["mean"])
        model.scale = np.array(data["scale"])
        model.weights = np.array(data["weights"])
        model.bias = float(data["bias"])
        return model

    def save(self, path: str | Path) -> None:
        Path(path).write_text(json.dumps(self.to_dict()), encoding="utf-8")

    @classmethod
    def load(cls, path: str | Path) -> "LogisticFusion":
        return cls.from_dict(json.loads(Path(path).read_text(encoding="utf-8")))


class PlattCalibrator:
    def __init__(self) -> None:
        self.model = LogisticFusion(l2=0.01)

    def fit(self, scores: np.ndarray, labels: np.ndarray) -> "PlattCalibrator":
        self.model.fit(np.asarray(scores, dtype=float).reshape(-1, 1), labels)
        return self

    def predict(self, scores: np.ndarray) -> np.ndarray:
        return self.model.predict(np.asarray(scores, dtype=float).reshape(-1, 1))


def threshold_at_false_alarm(
    scores: np.ndarray, labels: np.ndarray, max_far: float
) -> float:
    negatives = np.sort(scores[labels == 0])
    if negatives.size == 0:
        return 0.5
    index = min(int(np.ceil((1 - max_far) * len(negatives))), len(negatives) - 1)
    return float(negatives[index]) + 1e-9
