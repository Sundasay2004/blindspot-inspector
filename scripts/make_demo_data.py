"""Create a clearly labeled synthetic surface dataset for a local walkthrough."""

import argparse
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw


def make_surface(seed: int, defect: str | None = None) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    height, width = 256, 256
    base = np.full((height, width, 3), 176, dtype=np.int16)
    gradient = np.linspace(-9, 9, width, dtype=np.int16)[None, :, None]
    grain = rng.normal(0, 3.5, size=(height, width, 1)).astype(np.int16)
    base = np.clip(base + gradient + grain, 0, 255).astype(np.uint8)
    image = Image.fromarray(base, mode="RGB")
    mask = Image.new("L", (width, height), 0)
    image_draw, mask_draw = ImageDraw.Draw(image), ImageDraw.Draw(mask)

    # Fine, low-contrast repeating grooves emulate a brushed surface.
    for y in range(8, height, 18):
        shade = int(rng.integers(165, 183))
        image_draw.line((0, y, width, y), fill=(shade, shade, shade), width=1)

    if defect == "scratch":
        x, y = int(rng.integers(40, 200)), int(rng.integers(40, 200))
        end = (min(width - 1, x + int(rng.integers(20, 45))), min(height - 1, y + int(rng.integers(12, 32))))
        image_draw.line((x, y, *end), fill=(55, 59, 62), width=4)
        mask_draw.line((x, y, *end), fill=255, width=8)
    elif defect == "spot":
        x, y = int(rng.integers(55, 190)), int(rng.integers(55, 190))
        radius = int(rng.integers(9, 16))
        image_draw.ellipse((x - radius, y - radius, x + radius, y + radius), fill=(92, 91, 88))
        mask_draw.ellipse((x - radius, y - radius, x + radius, y + radius), fill=255)

    return np.asarray(image), np.asarray(mask)


def save_pair(image: np.ndarray, mask: np.ndarray, image_path: Path, mask_path: Path | None = None) -> None:
    image_path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(image).save(image_path)
    if mask_path:
        mask_path.parent.mkdir(parents=True, exist_ok=True)
        Image.fromarray(mask).save(mask_path)


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate synthetic demo images; not a factory benchmark")
    parser.add_argument("--output", type=Path, default=Path("data/synthetic_demo"))
    args = parser.parse_args()
    root = args.output
    for index in range(24):
        image, _ = make_surface(index)
        save_pair(image, np.zeros((256, 256), dtype=np.uint8), root / "train/good" / f"normal_{index:03}.png")
    for index, defect in enumerate(["scratch", "spot"] * 6):
        image, mask = make_surface(1000 + index, defect)
        save_pair(image, mask, root / "test" / f"sample_{index:03}.png",
                  root / "ground_truth" / f"sample_{index:03}.png")
    for index in range(6):
        image, mask = make_surface(3000 + index)
        save_pair(image, mask, root / "test" / f"normal_{index:03}.png",
                  root / "ground_truth" / f"normal_{index:03}.png")
    for index in range(8):
        image, _ = make_surface(2000 + index)
        save_pair(image, np.zeros((256, 256), dtype=np.uint8), root / "validation/good" / f"cal_{index:03}.png")
    print(f"Synthetic demo dataset created at {root}. Do not report it as a real-world benchmark.")


if __name__ == "__main__":
    main()
