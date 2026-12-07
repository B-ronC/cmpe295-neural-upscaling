"""Runtime benchmark: latency / FPS / memory of each model at VR-relevant input sizes.

Usage (from src/):
    python benchmark.py                                  # all bundles in ../weights + bicubic
    python benchmark.py --sizes 320x240 640x360 --stereo --iters 100 --device cpu

"Stereo" runs left+right eye as one batch of 2 (how the VR pipeline calls the engine).
Writes ../results/benchmark.csv, benchmark.json and benchmark.md.
"""

import argparse
import csv
import json
import platform
import time
from pathlib import Path

import numpy as np
import torch

from inference import BicubicEngine, SREngine


def device_memory_mb(device: str) -> float | None:
    if device.startswith("cuda"):
        return torch.cuda.max_memory_allocated() / 2**20
    if device == "mps":
        return torch.mps.driver_allocated_memory() / 2**20
    return None


def run(engine, width: int, height: int, batch: int, iters: int, warmup: int) -> dict:
    rng = np.random.default_rng(0)
    frames = [rng.integers(0, 256, (height, width, 3), dtype=np.uint8) for _ in range(batch)]
    for _ in range(warmup):
        engine.upscale_rgb_batch(frames)

    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()
    timings = []
    for _ in range(iters):
        start = time.perf_counter()
        engine.upscale_rgb_batch(frames)  # includes pre/post-processing and host<->device copies
        timings.append((time.perf_counter() - start) * 1000.0)

    timings = np.asarray(timings)
    device = str(getattr(engine, "device", "cpu"))
    return {
        "model": engine.name,
        "device": device,
        "input": f"{width}x{height}",
        "output": f"{width * engine.scale}x{height * engine.scale}",
        "frames_per_call": batch,
        "mean_ms": float(timings.mean()),
        "p50_ms": float(np.percentile(timings, 50)),
        "p95_ms": float(np.percentile(timings, 95)),
        "fps": float(1000.0 / timings.mean()),
        "memory_mb": device_memory_mb(device),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--models", nargs="*", default=None)
    parser.add_argument("--sizes", nargs="*", default=["320x240", "640x360", "640x480"], help="LR input WxH")
    parser.add_argument("--stereo", action="store_true", help="Also benchmark left+right eye batches")
    parser.add_argument("--iters", type=int, default=50)
    parser.add_argument("--warmup", type=int, default=5)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--out-dir", default="../results")
    args = parser.parse_args()

    model_paths = args.models if args.models is not None else sorted(str(p) for p in Path("../weights").glob("*.pt"))
    engines = [SREngine(path, device=args.device) for path in model_paths]
    engines = [BicubicEngine(s) for s in sorted({e.scale for e in engines} or {2})] + engines

    batches = [1, 2] if args.stereo else [1]
    rows = []
    for engine in engines:
        for size in args.sizes:
            width, height = (int(v) for v in size.lower().split("x"))
            for batch in batches:
                row = run(engine, width, height, batch, args.iters, args.warmup)
                rows.append(row)
                print(f"{row['model']:14s} {row['device']:5s} {row['input']:>8s} x{batch}  "
                      f"{row['mean_ms']:7.2f} ms  (p95 {row['p95_ms']:6.2f})  {row['fps']:7.1f} FPS")

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    with (out_dir / "benchmark.csv").open("w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
    hardware = {"platform": platform.platform(), "processor": platform.processor(), "torch": torch.__version__,
                "cuda": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
                "mps": torch.backends.mps.is_available()}
    (out_dir / "benchmark.json").write_text(json.dumps({"hardware": hardware, "results": rows}, indent=2))

    lines = ["| Model | Device | Input -> Output | Frames/call | Mean ms | p95 ms | FPS |", "|---|---|---|---|---|---|---|"]
    for r in rows:
        lines.append(f"| {r['model']} | {r['device']} | {r['input']} -> {r['output']} | {r['frames_per_call']} | "
                     f"{r['mean_ms']:.2f} | {r['p95_ms']:.2f} | {r['fps']:.1f} |")
    (out_dir / "benchmark.md").write_text(f"Hardware: {hardware}\n\n" + "\n".join(lines) + "\n")
    print(f"\nResults written to {out_dir.resolve()}")


if __name__ == "__main__":
    main()
