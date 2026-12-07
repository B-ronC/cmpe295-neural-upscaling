"""Measures image quality of every model against bicubic.

It tests clean input and degraded input (blur, noise and JPEG). It reports PSNR, SSIM and LPIPS,
and it writes ../results/eval.*.

    python evaluate.py
    python evaluate.py --models ../weights/fast_x2.pt --datasets Set5 --conditions clean
"""

import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np

from dataset.sr_dataset import SREvalDataset
from inference import BicubicEngine, SREngine
from utils.metrics import compute_sr_metrics_rgb_uint8
from utils.perceptual import lpips_available, lpips_distance


def sharpness(image_rgb: np.ndarray) -> float:
    """Variance of the Laplacian on grey-scale: a simple no-reference 'visual sharpness' score."""
    grey = cv2.cvtColor(image_rgb, cv2.COLOR_RGB2GRAY)
    return float(cv2.Laplacian(grey, cv2.CV_64F).var())


def evaluate_engine(engine, dataset: SREvalDataset, use_lpips: bool, image_dir: Path | None,
                    max_images: int) -> list[dict]:
    rows = []
    for index in range(len(dataset)):
        lr_pil, hr_pil = dataset.get_pil_pair(index)
        lr, hr = np.asarray(lr_pil), np.asarray(hr_pil)
        engine.reset()  # still images: no temporal history
        sr = engine.upscale_rgb(lr)[: hr.shape[0], : hr.shape[1]]
        psnr, ssim = compute_sr_metrics_rgb_uint8(sr, hr, shave=engine.scale)
        rows.append({
            "image": Path(dataset.hr_paths[index]).name,
            "psnr": psnr,
            "ssim": ssim,
            "lpips": lpips_distance(sr, hr, shave=engine.scale) if use_lpips else None,
            "sharpness": sharpness(sr),
            "latency_ms": engine.last_latency_ms,
        })
        if image_dir is not None and index < max_images:
            stem = Path(dataset.hr_paths[index]).stem
            image_dir.mkdir(parents=True, exist_ok=True)
            cv2.imwrite(str(image_dir / f"{stem}_{engine.name}.png"), cv2.cvtColor(sr, cv2.COLOR_RGB2BGR))
    return rows


def mean(rows: list[dict], key: str) -> float | None:
    values = [r[key] for r in rows if r[key] is not None]
    return float(np.mean(values)) if values else None


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--models", nargs="*", default=None, help="Model bundles (default: ../weights/*.pt)")
    parser.add_argument("--datasets", nargs="*", default=None,
                        help="Default: Set5 Set14 BSD100 Urban100, plus HIW and ActionNet (robot teleop) if prepared")
    parser.add_argument("--conditions", nargs="*", default=["clean", "stream"])
    parser.add_argument("--data-root", default="../data/test")
    parser.add_argument("--out-dir", default="../results")
    parser.add_argument("--device", default="auto")
    parser.add_argument("--no-lpips", action="store_true")
    parser.add_argument("--save-images", type=int, default=0, help="Save outputs for the first N images per dataset")
    args = parser.parse_args()

    if args.datasets is None:
        args.datasets = ["Set5", "Set14", "BSD100", "Urban100"] + [
            d for d in ("HIW", "ActionNet") if (Path(args.data_root) / d / "HR").exists()]
    model_paths = args.models if args.models is not None else sorted(str(p) for p in Path("../weights").glob("*.pt"))
    engines = [SREngine(path, device=args.device) for path in model_paths]
    scales = sorted({engine.scale for engine in engines}) or [2]
    engines = [BicubicEngine(scale) for scale in scales] + sorted(engines, key=lambda e: (e.scale, e.name))
    use_lpips = not args.no_lpips and lpips_available()
    if not use_lpips:
        print("LPIPS disabled (pip install lpips to enable).")

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    per_image, summary = [], []
    for condition in args.conditions:
        for dataset_name in args.datasets:
            for scale in scales:
                dataset = SREvalDataset(hr_dir=str(Path(args.data_root) / dataset_name / "HR"), scale=scale,
                                        degradation=None if condition == "clean" else condition)
                for engine in (e for e in engines if e.scale == scale):
                    engine.warmup()
                    image_dir = out_dir / "images" / condition / dataset_name if args.save_images else None
                    rows = evaluate_engine(engine, dataset, use_lpips, image_dir, args.save_images)
                    for row in rows:
                        per_image.append({"condition": condition, "dataset": dataset_name, "model": engine.name,
                                          "scale": scale, **row})
                    summary.append({
                        "condition": condition, "dataset": dataset_name, "model": engine.name, "scale": scale,
                        "images": len(rows), "psnr": mean(rows, "psnr"), "ssim": mean(rows, "ssim"),
                        "lpips": mean(rows, "lpips"), "sharpness": mean(rows, "sharpness"),
                        "latency_ms": float(np.median([r["latency_ms"] for r in rows])),
                    })
                    s = summary[-1]
                    lp = f"  LPIPS {s['lpips']:.4f}" if s["lpips"] is not None else ""
                    print(f"{condition:6s} {dataset_name:8s} x{scale} {engine.name:14s} "
                          f"PSNR {s['psnr']:.2f}  SSIM {s['ssim']:.4f}{lp}", flush=True)

    for path, rows in ((out_dir / "eval_per_image.csv", per_image), (out_dir / "eval.csv", summary)):
        with path.open("w", newline="") as file:
            writer = csv.DictWriter(file, fieldnames=list(rows[0].keys()))
            writer.writeheader()
            writer.writerows(rows)
    (out_dir / "eval.json").write_text(json.dumps(
        {"models": [e.describe() for e in engines], "lpips": use_lpips, "summary": summary}, indent=2))

    # Markdown: one table per condition, PSNR / SSIM / LPIPS per dataset.
    sections = []
    for condition in args.conditions:
        table = defaultdict(dict)
        for s in (x for x in summary if x["condition"] == condition):
            cell = f"{s['psnr']:.2f} / {s['ssim']:.4f}" + (f" / {s['lpips']:.3f}" if s["lpips"] is not None else "")
            table[(s["scale"], s["model"])][s["dataset"]] = cell
        metric = "PSNR / SSIM / LPIPS" if use_lpips else "PSNR / SSIM"
        lines = [f"**{condition}** input ({metric})", "",
                 "| Scale | Model | " + " | ".join(args.datasets) + " |", "|---|---|" + "---|" * len(args.datasets)]
        for (scale, model), cells in sorted(table.items(), key=lambda kv: (kv[0][0], not kv[0][1].startswith("bicubic"),
                                                                           kv[0][1])):
            lines.append(f"| x{scale} | {model} | " + " | ".join(cells.get(d, "-") for d in args.datasets) + " |")
        sections.append("\n".join(lines))
    (out_dir / "eval.md").write_text("\n\n".join(sections) + "\n")
    print("\n\n".join(sections))
    print(f"\nResults written to {out_dir.resolve()}")


if __name__ == "__main__":
    main()
