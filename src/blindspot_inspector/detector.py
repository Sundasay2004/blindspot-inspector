"""Patch-level nearest-neighbor anomaly detector for normal-only training."""

from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from torchvision.models import ResNet18_Weights, resnet18


class PatchMemoryDetector:
    """A compact PatchCore-style model using frozen ResNet18 patch embeddings.

    The backbone is pretrained; the memory bank is built from defect-free images.
    This implementation favors readability and auditability over benchmark speed.
    """

    def __init__(self, device: str | None = None, bank_size: int = 2048):
        self.device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
        self.bank_size = bank_size
        self.backbone = resnet18(weights=ResNet18_Weights.DEFAULT).to(self.device).eval()
        self._features: dict[str, torch.Tensor] = {}
        self.backbone.layer2.register_forward_hook(self._hook("layer2"))
        self.backbone.layer3.register_forward_hook(self._hook("layer3"))
        self.memory_bank: torch.Tensor | None = None
        self.threshold: float | None = None
        self.model_version = "patch-memory-resnet18-v1"
        self.mean = torch.tensor([0.485, 0.456, 0.406], device=self.device).view(1, 3, 1, 1)
        self.std = torch.tensor([0.229, 0.224, 0.225], device=self.device).view(1, 3, 1, 1)

    def _hook(self, name: str):
        def save(_module, _inputs, output):
            self._features[name] = output

        return save

    def _tensor(self, image: np.ndarray) -> torch.Tensor:
        resized = Image.fromarray(image.astype(np.uint8)).resize((256, 256), Image.Resampling.BILINEAR)
        array = np.asarray(resized, dtype=np.float32) / 255.0
        tensor = torch.from_numpy(array).permute(2, 0, 1).unsqueeze(0).to(self.device)
        return (tensor - self.mean) / self.std

    @torch.inference_mode()
    def embed(self, image: np.ndarray) -> torch.Tensor:
        self._features.clear()
        self.backbone(self._tensor(image))
        fine = self._features["layer2"]
        coarse = F.interpolate(self._features["layer3"], size=fine.shape[-2:], mode="bilinear", align_corners=False)
        features = torch.cat([fine, coarse], dim=1)
        features = F.normalize(features, p=2, dim=1)
        return features[0].permute(1, 2, 0).reshape(-1, features.shape[1])

    def fit(self, normal_paths: list[Path], calibration_paths: list[Path] | None = None) -> None:
        if not normal_paths:
            raise ValueError("Provide at least one defect-free training image")
        patches = [self.embed(self._read(path)).cpu() for path in normal_paths]
        candidates = torch.cat(patches, dim=0)
        if len(candidates) > self.bank_size:
            torch.manual_seed(42)
            indices = torch.randperm(len(candidates))[: self.bank_size]
            candidates = candidates[indices]
        self.memory_bank = candidates.to(self.device).contiguous()

        calibration_paths = calibration_paths or normal_paths
        calibration_scores = [self.predict(self._read(path))["score"] for path in calibration_paths]
        self.threshold = float(np.quantile(calibration_scores, 0.995))

    @staticmethod
    def _read(path: Path) -> np.ndarray:
        with Image.open(path) as image:
            return np.asarray(image.convert("RGB"))

    @torch.inference_mode()
    def predict(self, image: np.ndarray) -> dict:
        if self.memory_bank is None:
            raise RuntimeError("Detector has not been fitted or loaded")
        patches = self.embed(image)
        # Nearest cosine distance because feature vectors are L2-normalized.
        distances = 1.0 - patches @ self.memory_bank.T
        nearest = distances.min(dim=1).values.clamp(min=0)
        side = int(np.sqrt(len(nearest)))
        anomaly_map = nearest.reshape(1, 1, side, side)
        anomaly_map = F.interpolate(anomaly_map, size=(256, 256), mode="bilinear", align_corners=False)
        map_np = anomaly_map[0, 0].cpu().numpy()
        score = float(np.quantile(map_np, 0.99))
        threshold = self.threshold
        broad_anomaly_fraction = float(np.mean(map_np >= threshold)) if threshold is not None else 0.0
        return {"score": score, "map": map_np, "threshold": threshold,
                "broad_anomaly_fraction": broad_anomaly_fraction}

    def save(self, path: Path) -> None:
        if self.memory_bank is None or self.threshold is None:
            raise RuntimeError("Fit the detector before saving")
        path.parent.mkdir(parents=True, exist_ok=True)
        torch.save(
            {"memory_bank": self.memory_bank.detach().cpu(), "threshold": self.threshold,
             "bank_size": self.bank_size, "model_version": self.model_version},
            path,
        )

    def load(self, path: Path) -> None:
        payload = torch.load(path, map_location="cpu", weights_only=True)
        self.memory_bank = payload["memory_bank"].to(self.device)
        self.threshold = float(payload["threshold"])
        self.bank_size = int(payload.get("bank_size", self.bank_size))
        self.model_version = str(payload.get("model_version", self.model_version))
