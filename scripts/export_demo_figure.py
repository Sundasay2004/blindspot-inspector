"""Render a labeled synthetic walkthrough from the trained model output."""

import argparse
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from blindspot_inspector.detector import PatchMemoryDetector


def load_font(size: int, bold: bool = False) -> ImageFont.ImageFont:
    candidates = [
        Path("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf" if bold
             else "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"),
    ]
    for path in candidates:
        if path.exists():
            return ImageFont.truetype(str(path), size=size)
    return ImageFont.load_default()


def main() -> None:
    parser = argparse.ArgumentParser(description="Export an honest, synthetic-only model preview image")
    parser.add_argument("--image", type=Path, default=Path("data/synthetic_demo/test/sample_000.png"))
    parser.add_argument("--mask", type=Path, default=Path("data/synthetic_demo/ground_truth/sample_000.png"))
    parser.add_argument("--model", type=Path, default=Path("artifacts/patch_memory_demo.pt"))
    parser.add_argument("--output", type=Path, default=Path("docs/assets/synthetic_demo_preview.png"))
    args = parser.parse_args()

    image = np.asarray(Image.open(args.image).convert("RGB"))
    mask = Image.open(args.mask).convert("L")
    detector = PatchMemoryDetector()
    detector.load(args.model)
    prediction = detector.predict(image)
    heatmap = cv2.applyColorMap(cv2.normalize(prediction["map"], None, 0, 255,
                                               cv2.NORM_MINMAX).astype(np.uint8), cv2.COLORMAP_TURBO)
    overlay = cv2.addWeighted(cv2.cvtColor(image, cv2.COLOR_RGB2BGR), 0.58,
                              cv2.resize(heatmap, (image.shape[1], image.shape[0])), 0.42, 0)
    overlay = cv2.cvtColor(overlay, cv2.COLOR_BGR2RGB)

    width, height = 1600, 920
    canvas = Image.new("RGB", (width, height), "#0b1220")
    draw = ImageDraw.Draw(canvas)
    title_font, body_font, small_font = load_font(44, True), load_font(25), load_font(18)
    draw.text((64, 42), "BLINDSPOT INSPECTOR", font=title_font, fill="#f4f7fb")
    draw.text((66, 104), "Normal-only visual anomaly detection · synthetic walkthrough", font=body_font,
              fill="#a8b6cc")
    draw.rounded_rectangle((64, 158, width - 64, 218), radius=18, fill="#552827")
    draw.text((88, 174), "SYNTHETIC DEMO — NOT A REAL FACTORY BENCHMARK", font=body_font, fill="#ffe0dc")

    panel_width, top, panel_height = 465, 270, 460
    sources = [(image, "INPUT IMAGE"), (overlay, "MODEL HEATMAP OVERLAY"),
               (np.asarray(mask.convert("RGB")), "SYNTHETIC GROUND TRUTH")]
    for index, (pixels, label) in enumerate(sources):
        left = 64 + index * (panel_width + 24)
        draw.rounded_rectangle((left, top, left + panel_width, top + panel_height), radius=16, fill="#141e30")
        draw.text((left + 18, top + 16), label, font=small_font, fill="#c6d3e4")
        preview = Image.fromarray(pixels.astype(np.uint8)).resize((panel_width - 32, panel_width - 32))
        canvas.paste(preview, (left + 16, top + 56))

    score = prediction["score"]
    threshold = prediction["threshold"]
    decision = "LIKELY NORMAL" if score < threshold * 0.92 else "HUMAN REVIEW"
    draw.text((66, 770), f"Decision: {decision}   ·   Score: {score:.4f}   ·   Demo threshold: {threshold:.4f}",
              font=body_font, fill="#f4f7fb")
    draw.text((66, 822), "Synthetic scratches/spots are used only to demonstrate the pipeline. Benchmark with licensed,",
              font=small_font, fill="#a8b6cc")
    draw.text((66, 849), "held-out product data before drawing any real-world conclusions.",
              font=small_font, fill="#a8b6cc")

    args.output.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(args.output, quality=95)
    print(f"Saved synthetic-only visualization to {args.output}")


if __name__ == "__main__":
    main()
