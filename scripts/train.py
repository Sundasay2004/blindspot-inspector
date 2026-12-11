import argparse
from pathlib import Path

from blindspot_inspector.baselines import PatchStatsDetector
from blindspot_inspector.detector import PatchMemoryDetector


def images_in(directory: Path) -> list[Path]:
    valid = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}
    return sorted(path for path in directory.rglob("*") if path.suffix.lower() in valid)


def main() -> None:
    parser = argparse.ArgumentParser(description="Train BlindSpot Inspector on normal-only product images")
    parser.add_argument("--normal-dir", type=Path, required=True, help="Defect-free training images")
    parser.add_argument("--calibration-dir", type=Path, help="Held-out defect-free images for threshold calibration")
    parser.add_argument("--output", type=Path, default=Path("artifacts/model.pt"))
    parser.add_argument("--bank-size", type=int, default=2048)
    parser.add_argument("--backend", choices=["patch_memory", "patch_stats"], default="patch_memory")
    args = parser.parse_args()

    normal = images_in(args.normal_dir)
    calibration = images_in(args.calibration_dir) if args.calibration_dir else None
    detector = (PatchStatsDetector() if args.backend == "patch_stats"
                else PatchMemoryDetector(bank_size=args.bank_size))
    detector.fit(normal, calibration)
    detector.save(args.output)
    print(f"Saved {args.output} | normal images: {len(normal)} | threshold: {detector.threshold:.6f}")
    if calibration is None:
        print("Warning: threshold calibrated on training images. Prefer a held-out --calibration-dir.")


if __name__ == "__main__":
    main()
