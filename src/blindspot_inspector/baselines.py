"""Classical patch-statistics baseline for model comparison."""

from pathlib import Path

import cv2
import joblib
import numpy as np
from PIL import Image
from sklearn.ensemble import IsolationForest


class PatchStatsDetector:
    """Isolation Forest over local color and gradient statistics."""

    def __init__(self, random_state: int = 42):
        self.model = IsolationForest(n_estimators=200, contamination="auto", random_state=random_state)
        self.threshold: float | None = None
        self.model_version = "patch-stats-isolation-forest-v1"

    @staticmethod
    def _read(path: Path) -> np.ndarray:
        with Image.open(path) as image:
            return np.asarray(image.convert("RGB"))

    @staticmethod
    def _features(image: np.ndarray) -> np.ndarray:
        image = cv2.resize(image, (256, 256), interpolation=cv2.INTER_AREA)
        gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
        gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
        gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
        features = []
        for y in range(0, 256, 16):
            for x in range(0, 256, 16):
                color_patch = image[y:y + 16, x:x + 16].astype(np.float32) / 255.0
                gray_patch = gray[y:y + 16, x:x + 16].astype(np.float32) / 255.0
                edge_patch = np.sqrt(gx[y:y + 16, x:x + 16] ** 2 + gy[y:y + 16, x:x + 16] ** 2)
                features.append([
                    *color_patch.mean(axis=(0, 1)), *color_patch.std(axis=(0, 1)),
                    float(gray_patch.mean()), float(gray_patch.std()),
                    float(edge_patch.mean()), float(edge_patch.std()),
                ])
        return np.asarray(features, dtype=np.float32)

    def _map_and_score(self, image: np.ndarray) -> tuple[np.ndarray, float]:
        patch_scores = -self.model.score_samples(self._features(image))
        small_map = patch_scores.reshape(16, 16)
        anomaly_map = cv2.resize(small_map, (256, 256), interpolation=cv2.INTER_CUBIC)
        return anomaly_map, float(np.quantile(anomaly_map, 0.99))

    def fit(self, normal_paths: list[Path], calibration_paths: list[Path] | None = None) -> None:
        if not normal_paths:
            raise ValueError("Provide at least one defect-free training image")
        feature_sets = [self._features(self._read(path)) for path in normal_paths]
        self.model.fit(np.concatenate(feature_sets, axis=0))
        calibration_paths = calibration_paths or normal_paths
        scores = [self._map_and_score(self._read(path))[1] for path in calibration_paths]
        self.threshold = float(np.quantile(scores, 0.995))

    def predict(self, image: np.ndarray) -> dict:
        if self.threshold is None:
            raise RuntimeError("Detector has not been fitted or loaded")
        anomaly_map, score = self._map_and_score(image)
        return {"score": score, "map": anomaly_map, "threshold": self.threshold,
                "broad_anomaly_fraction": float(np.mean(anomaly_map >= self.threshold))}

    def save(self, path: Path) -> None:
        if self.threshold is None:
            raise RuntimeError("Fit the detector before saving")
        path.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump({"model": self.model, "threshold": self.threshold,
                     "model_version": self.model_version}, path)

    def load(self, path: Path) -> None:
        payload = joblib.load(path)
        self.model = payload["model"]
        self.threshold = float(payload["threshold"])
        self.model_version = str(payload.get("model_version", self.model_version))
