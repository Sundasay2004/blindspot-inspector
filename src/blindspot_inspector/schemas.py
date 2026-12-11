from typing import Literal

from pydantic import BaseModel, Field


class QualityReport(BaseModel):
    passed: bool
    reasons: list[str] = Field(default_factory=list)
    width: int
    height: int
    blur_score: float
    mean_brightness: float


class Evidence(BaseModel):
    source: str
    section: str
    excerpt: str
    relevance: float


class InspectionReport(BaseModel):
    inspection_id: str
    status: Literal["inspected", "image_rejected"]
    decision: Literal["likely_normal", "review", "anomaly_suspected", "image_rejected"]
    anomaly_score: float | None = None
    threshold: float | None = None
    broad_anomaly_fraction: float | None = None
    possible_shift: bool = False
    quality: QualityReport
    review_reasons: list[str] = Field(default_factory=list)
    heatmap_png_base64: str | None = None
    evidence: list[Evidence] = Field(default_factory=list)
    model_version: str | None = None


class FeedbackRequest(BaseModel):
    inspection_id: str
    decision: Literal["confirmed_defect", "false_alarm", "unclear"]
    reviewer: str = "anonymous"
    note: str = ""
