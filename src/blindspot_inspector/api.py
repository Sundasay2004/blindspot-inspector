import base64
import io
import json
import uuid
from datetime import datetime, timezone
from pathlib import Path

import cv2
import numpy as np
from fastapi import FastAPI, File, HTTPException, UploadFile
from PIL import Image, UnidentifiedImageError

from blindspot_inspector.baselines import PatchStatsDetector
from blindspot_inspector.config import settings
from blindspot_inspector.detector import PatchMemoryDetector
from blindspot_inspector.quality import assess_image
from blindspot_inspector.retrieval import ManualRetriever
from blindspot_inspector.schemas import FeedbackRequest, InspectionReport

app = FastAPI(title="BlindSpot Inspector", version="0.1.0", description="Human-reviewed visual inspection prototype")
detector: PatchMemoryDetector | PatchStatsDetector | None = None
retriever = ManualRetriever(Path(settings.manuals_dir))


@app.on_event("startup")
def load_model() -> None:
    global detector
    path = Path(settings.model_path)
    if path.exists():
        if settings.model_backend == "patch_stats":
            detector = PatchStatsDetector()
        else:
            detector = PatchMemoryDetector()
        detector.load(path)


@app.get("/health")
def health() -> dict:
    return {"status": "ok", "model_loaded": detector is not None,
            "model_version": detector.model_version if detector else None,
            "manual_passages": len(retriever.passages)}


@app.post("/inspect", response_model=InspectionReport)
async def inspect_image(file: UploadFile = File(...)) -> InspectionReport:
    if not detector:
        raise HTTPException(status_code=503, detail="No trained model loaded. Fit a model and set BLINDSPOT_MODEL_PATH.")
    raw = await file.read(settings.max_image_bytes + 1)
    if len(raw) > settings.max_image_bytes:
        raise HTTPException(status_code=413, detail="Image exceeds the 12 MB upload limit")
    try:
        with Image.open(io.BytesIO(raw)) as pil_image:
            image = np.asarray(pil_image.convert("RGB"))
    except (UnidentifiedImageError, OSError) as exc:
        raise HTTPException(status_code=400, detail="Upload must be a supported image file") from exc

    quality = assess_image(image)
    if not quality.passed:
        return InspectionReport(inspection_id=str(uuid.uuid4()), status="image_rejected",
                                decision="image_rejected", quality=quality.to_dict(),
                                review_reasons=quality.reasons, model_version=detector.model_version)

    prediction = detector.predict(image)
    score = prediction["score"]
    threshold = float(prediction["threshold"])
    lower_bound = threshold * (1 - settings.review_band)
    upper_bound = threshold * (1 + settings.review_band)
    if score < lower_bound:
        decision = "likely_normal"
        reasons = []
    elif score <= upper_bound:
        decision = "review"
        reasons = ["Score is near the calibrated boundary; human confirmation is required"]
    else:
        decision = "anomaly_suspected"
        reasons = ["Anomaly score is above the calibrated boundary; confirm with a human reviewer"]
    possible_shift = prediction["broad_anomaly_fraction"] >= 0.40
    if possible_shift:
        reasons.append("Unusual regions cover much of the image; check for a camera, lighting, or product-version shift")
        if decision == "likely_normal":
            decision = "review"

    heatmap = prediction["map"]
    scaled = cv2.normalize(heatmap, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
    colored = cv2.applyColorMap(scaled, cv2.COLORMAP_TURBO)
    overlay = cv2.addWeighted(cv2.cvtColor(image, cv2.COLOR_RGB2BGR), 0.60,
                              cv2.resize(colored, (image.shape[1], image.shape[0])), 0.40, 0)
    success, encoded = cv2.imencode(".png", overlay)
    if not success:
        raise HTTPException(status_code=500, detail="Could not encode the anomaly overlay")

    evidence_query = "camera lighting product version shift" if possible_shift else "surface anomaly inspection defect review"
    evidence = retriever.search(evidence_query)
    return InspectionReport(
        inspection_id=str(uuid.uuid4()), status="inspected", decision=decision,
        anomaly_score=score, threshold=threshold,
        broad_anomaly_fraction=prediction["broad_anomaly_fraction"], possible_shift=possible_shift,
        quality=quality.to_dict(), review_reasons=reasons,
        heatmap_png_base64=base64.b64encode(encoded).decode("ascii"), evidence=evidence,
        model_version=detector.model_version,
    )


@app.post("/feedback")
def save_feedback(feedback: FeedbackRequest) -> dict:
    destination = Path(settings.feedback_path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    row = feedback.model_dump() | {"created_at": datetime.now(timezone.utc).isoformat()}
    with destination.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(row, ensure_ascii=False) + "\n")
    return {"saved": True, "inspection_id": feedback.inspection_id}
