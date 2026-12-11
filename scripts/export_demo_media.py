"""Render a synthetic-only dashboard preview and sample walkthrough video.

These are authored preview visuals based on an actual inference result. They are
not captured screenshots or a screen recording of the running Streamlit app.
"""

from __future__ import annotations

import argparse
import subprocess
import tempfile
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from blindspot_inspector.detector import PatchMemoryDetector
from blindspot_inspector.quality import assess_image
from blindspot_inspector.retrieval import ManualRetriever


def font(size: int, bold: bool = False) -> ImageFont.ImageFont:
    path = Path("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf" if bold
                else "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf")
    return ImageFont.truetype(str(path), size) if path.exists() else ImageFont.load_default()


def image_fit(source: Image.Image, size: tuple[int, int]) -> Image.Image:
    source = source.convert("RGB")
    source.thumbnail(size, Image.Resampling.LANCZOS)
    panel = Image.new("RGB", size, "#0f1727")
    panel.paste(source, ((size[0] - source.width) // 2, (size[1] - source.height) // 2))
    return panel


def create_scene(
    base: Image.Image,
    input_image: Image.Image,
    overlay_image: Image.Image,
    score: float,
    threshold: float,
    quality_passed: bool,
    evidence: list[dict],
    stage: str,
) -> Image.Image:
    canvas = base.copy()
    draw = ImageDraw.Draw(canvas)
    title, body, small, tiny = font(34, True), font(21, True), font(17), font(14)
    fg, muted = "#f3f6fb", "#aebbd0"

    draw.text((56, 28), "BlindSpot Inspector", font=title, fill=fg)
    draw.text((58, 74), "Human-reviewed visual anomaly inspection", font=small, fill=muted)
    draw.rounded_rectangle((50, 110, 1350, 158), radius=12, fill="#512a2d")
    draw.text((70, 123), "SYNTHETIC DEMO DATA · NOT A FACTORY BENCHMARK", font=small, fill="#ffdedb")

    if stage == "start":
        draw.text((56, 194), "1  Sample image", font=body, fill=fg)
        draw.rounded_rectangle((50, 230, 1350, 698), radius=18, fill="#141e30")
        sample = image_fit(input_image, (520, 400))
        canvas.paste(sample, (88, 255))
        draw.text((650, 270), "Upload a product image to inspect", font=body, fill=fg)
        draw.text((650, 316), "Sample: generated surface with a synthetic scratch", font=small, fill=muted)
        draw.rounded_rectangle((650, 372, 930, 430), radius=12, fill="#1675d1")
        draw.text((687, 390), "Inspect image", font=body, fill="white")
        draw.text((650, 470), "Capture quality checks run before model scoring.", font=small, fill=muted)

    elif stage == "processing":
        draw.text((56, 194), "2  Model analysis", font=body, fill=fg)
        draw.rounded_rectangle((50, 230, 1350, 698), radius=18, fill="#141e30")
        canvas.paste(image_fit(input_image, (520, 400)), (88, 255))
        draw.text((650, 282), "Comparing local features with the normal-only memory", font=body, fill=fg)
        draw.text((650, 330), "The model scores image patches and builds a heatmap.", font=small, fill=muted)
        draw.rounded_rectangle((650, 392, 1220, 414), radius=10, fill="#27354b")
        draw.rounded_rectangle((650, 392, 990, 414), radius=10, fill="#31a9ce")
        draw.text((650, 446), "Quality gate: " + ("passed" if quality_passed else "rejected"), font=small, fill="#73dcaa")

    elif stage in {"result", "evidence"}:
        draw.text((56, 194), "3  Inspection result", font=body, fill=fg)
        draw.rounded_rectangle((50, 230, 1350, 332), radius=18, fill="#141e30")
        draw.rounded_rectangle((76, 252, 285, 309), radius=14, fill="#6b3927")
        draw.text((94, 269), "ANOMALY SUSPECTED", font=font(15, True), fill="#ffe0b2")
        draw.text((325, 247), f"Score  {score:.4f}", font=body, fill=fg)
        draw.text((325, 283), f"Threshold  {threshold:.4f}", font=small, fill=muted)
        draw.text((650, 247), "Capture quality  PASSED" if quality_passed else "Capture quality  REJECTED", font=body, fill=fg)
        draw.text((650, 283), "Human confirmation required", font=small, fill="#f1c37a")

        draw.rounded_rectangle((50, 350, 686, 660), radius=18, fill="#141e30")
        draw.rounded_rectangle((714, 350, 1350, 660), radius=18, fill="#141e30")
        draw.text((74, 368), "INPUT SAMPLE", font=small, fill=muted)
        draw.text((738, 368), "ANOMALY LOCALIZATION", font=small, fill=muted)
        canvas.paste(image_fit(input_image, (570, 248)), (82, 402))
        canvas.paste(image_fit(overlay_image, (570, 248)), (746, 402))

        draw.rounded_rectangle((50, 680, 1350, 842), radius=18, fill="#141e30")
        draw.text((74, 698), "REVIEW GUIDANCE FROM SOP", font=small, fill=muted)
        if evidence:
            item = evidence[0]
            draw.text((74, 728), f"{item['source']}  ·  {item['section']}", font=body, fill=fg)
            text = item["excerpt"][:155]
            draw.text((74, 764), text, font=tiny, fill=muted)
        else:
            draw.text((74, 735), "No relevant SOP passage was retrieved for this query.", font=small, fill=muted)
        if stage == "evidence":
            draw.rounded_rectangle((1020, 710, 1310, 792), radius=14, outline="#58c9a5", width=3)
            draw.text((1050, 739), "Reviewer decision pending", font=tiny, fill="#9cead1")

    draw.text((54, 862), "Rendered walkthrough from the actual model output · generated synthetic sample · not a live UI capture",
              font=tiny, fill="#cf9e9e")
    return canvas


def main() -> None:
    parser = argparse.ArgumentParser(description="Export labeled synthetic demo media from the local model")
    parser.add_argument("--image", type=Path, default=Path("data/synthetic_demo/test/sample_000.png"))
    parser.add_argument("--model", type=Path, default=Path("artifacts/patch_memory_demo.pt"))
    parser.add_argument("--manuals", type=Path, default=Path("manuals"))
    parser.add_argument("--output-dir", type=Path, default=Path("docs/assets"))
    args = parser.parse_args()

    image = np.asarray(Image.open(args.image).convert("RGB"))
    quality = assess_image(image)
    detector = PatchMemoryDetector()
    detector.load(args.model)
    prediction = detector.predict(image)
    score, threshold = float(prediction["score"]), float(prediction["threshold"])
    scaled = cv2.normalize(prediction["map"], None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
    heat = cv2.applyColorMap(scaled, cv2.COLORMAP_TURBO)
    overlay = cv2.addWeighted(cv2.cvtColor(image, cv2.COLOR_RGB2BGR), 0.60,
                              cv2.resize(heat, (image.shape[1], image.shape[0])), 0.40, 0)
    retriever = ManualRetriever(args.manuals)
    evidence = retriever.search("surface anomaly inspection defect review")

    args.output_dir.mkdir(parents=True, exist_ok=True)
    base = Image.new("RGB", (1400, 900), "#0b1220")
    source = Image.fromarray(image)
    overlay_image = Image.fromarray(cv2.cvtColor(overlay, cv2.COLOR_BGR2RGB))
    dashboard = create_scene(base, source, overlay_image, score, threshold, quality.passed, evidence, "result")
    preview_path = args.output_dir / "dashboard_result_preview.jpg"
    dashboard.save(preview_path, quality=92, optimize=True)

    stages = ["start", "processing", "result", "evidence"]
    with tempfile.TemporaryDirectory(prefix="blindspot_media_") as temp_dir:
        frame_root = Path(temp_dir)
        list_path = frame_root / "scenes.txt"
        lines = []
        for stage_index, stage in enumerate(stages):
            frame = create_scene(base, source, overlay_image, score, threshold, quality.passed, evidence, stage)
            path = frame_root / f"scene_{stage_index}.png"
            frame.save(path)
            lines.extend([f"file '{path.as_posix()}'", "duration 2"])
        lines.append(f"file '{(frame_root / f'scene_{len(stages) - 1}.png').as_posix()}'")
        list_path.write_text("\n".join(lines), encoding="utf-8")
        video_path = args.output_dir / "sample_inspection_walkthrough.mp4"
        subprocess.run([
            "ffmpeg", "-y", "-loglevel", "error", "-f", "concat", "-safe", "0",
            "-i", str(list_path), "-vf", "fps=24,scale=1120:720:flags=lanczos,pad=1280:720:80:0:black",
            "-c:v", "libx264", "-preset", "medium", "-crf", "24", "-pix_fmt", "yuv420p",
            "-movflags", "+faststart", str(video_path),
        ], check=True)

    result = {
        "sample": args.image.as_posix(), "decision": "anomaly_suspected" if score > threshold * 1.08 else "review",
        "score": round(score, 4), "threshold": round(threshold, 4),
        "quality_passed": quality.passed, "synthetic_only": True,
        "visuals_are_live_ui_captures": False,
    }
    print(result)
    print(f"Saved {preview_path} and {video_path}")


if __name__ == "__main__":
    main()
