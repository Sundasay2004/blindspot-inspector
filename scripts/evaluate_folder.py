import argparse
import json
import platform
import time
from pathlib import Path

import numpy as np
from PIL import Image
from sklearn.metrics import average_precision_score, roc_auc_score

from blindspot_inspector.baselines import PatchStatsDetector
from blindspot_inspector.detector import PatchMemoryDetector


def image_files(directory: Path) -> list[Path]:
    return sorted(p for p in directory.rglob("*") if p.suffix.lower() in {".png", ".jpg", ".jpeg", ".bmp"})


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate a trained detector against image masks")
    parser.add_argument("--images", type=Path, required=True, help="Test image folder")
    parser.add_argument("--masks", type=Path, required=True, help="Pixel-mask folder; normal masks should be all black")
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--backend", choices=["patch_memory", "patch_stats"], default="patch_memory")
    parser.add_argument("--output", type=Path, default=Path("reports/metrics.json"))
    args = parser.parse_args()

    detector = PatchStatsDetector() if args.backend == "patch_stats" else PatchMemoryDetector()
    detector.load(args.model)
    image_scores: list[float] = []
    image_labels: list[int] = []
    pixel_scores: list[np.ndarray] = []
    pixel_labels: list[np.ndarray] = []
    missing_masks: list[str] = []
    elapsed_seconds = 0.0

    for path in image_files(args.images):
        mask_path = args.masks / f"{path.stem}.png"
        if not mask_path.exists():
            missing_masks.append(str(path))
            continue
        with Image.open(path) as im:
            image = np.asarray(im.convert("RGB"))
        with Image.open(mask_path) as im:
            mask = np.asarray(im.convert("L")) > 0
        started = time.perf_counter()
        pred = detector.predict(image)
        elapsed_seconds += time.perf_counter() - started
        anomaly_map = pred["map"]
        mask_img = Image.fromarray(mask.astype(np.uint8)).resize((256, 256), Image.Resampling.NEAREST)
        mask = np.asarray(mask_img).reshape(-1)
        image_scores.append(pred["score"])
        image_labels.append(int(mask.any()))
        pixel_scores.append(anomaly_map.reshape(-1))
        pixel_labels.append(mask.astype(np.uint8))

    if not image_labels or len(set(image_labels)) < 2:
        raise SystemExit("Need labeled normal and anomalous examples with matching mask filenames")
    y_pixel = np.concatenate(pixel_labels)
    score_pixel = np.concatenate(pixel_scores)
    threshold = float(detector.threshold)
    predicted_anomaly = np.asarray(image_scores) >= threshold
    labels = np.asarray(image_labels, dtype=bool)
    result = {
        "images_evaluated": len(image_labels),
        "images_skipped_missing_mask": len(missing_masks),
        "image_auroc": float(roc_auc_score(image_labels, image_scores)),
        "image_average_precision": float(average_precision_score(image_labels, image_scores)),
        "pixel_auroc": float(roc_auc_score(y_pixel, score_pixel)),
        "pixel_average_precision": float(average_precision_score(y_pixel, score_pixel)),
        "model_threshold": threshold,
        "false_reject_rate_at_threshold": float(np.mean(predicted_anomaly[~labels])) if np.any(~labels) else None,
        "defect_recall_at_threshold": float(np.mean(predicted_anomaly[labels])) if np.any(labels) else None,
        "mean_inference_ms": float(elapsed_seconds * 1000 / len(image_labels)),
        "hardware_platform": platform.platform(),
        "warning": "Aggregate metrics can hide poor categories. Report category-wise results and hardware/latency separately.",
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
