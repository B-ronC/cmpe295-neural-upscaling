"""Measures video quality and stability, frame by frame.

It reports PSNR, SSIM, LPIPS, tOF, flicker and the left-right gap for stereo clips.

    python evaluate_video.py                                            # Vid4
    python evaluate_video.py --video-root ../data/test_video/HIW_stereo # robot stereo clips
"""

import argparse
import csv
import json
from pathlib import Path

import numpy as np

from dataset.sr_dataset import VideoEvalDataset
from inference import BicubicEngine, SREngine
from utils.degradations import STREAM_PRESET, DegradationConfig, degrade_deterministic
from utils.metrics import compute_sr_metrics_rgb_uint8
from utils.perceptual import lpips_available, lpips_distance
from utils.temporal import temporal_metrics


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--models", nargs="*", default=None)
    parser.add_argument("--scale", type=int, default=2)
    parser.add_argument("--video-root", default="../data/test_video/Vid4")
    parser.add_argument("--conditions", nargs="*", default=["clean", "stream"])
    parser.add_argument("--max-frames", type=int, default=None)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--no-lpips", action="store_true")
    parser.add_argument("--out-dir", default="../results")
    parser.add_argument("--tag", default=None, help="results file suffix, default: name of the video root "
                                                    "(Vid4 -> eval_video.*, others -> eval_video_<name>.*)")
    args = parser.parse_args()

    paths = args.models if args.models is not None else sorted(str(p) for p in Path("../weights").glob("*.pt"))
    engines = [e for e in (SREngine(p, device=args.device) for p in paths) if e.scale == args.scale]
    engines = [BicubicEngine(args.scale)] + sorted(engines, key=lambda e: e.name)
    use_lpips = not args.no_lpips and lpips_available()
    dataset = VideoEvalDataset(args.video_root, scale=args.scale, max_frames=args.max_frames)
    stream_cfg = DegradationConfig.from_dict(STREAM_PRESET)

    rows = []
    for condition in args.conditions:
        clips = []
        for index in range(len(dataset)):
            pairs = dataset.frames(index)
            if condition == "stream":
                pairs = [(degrade_deterministic(hr, args.scale, stream_cfg, seed=1000 * index + t), hr)
                         for t, (_, hr) in enumerate(pairs)]
            clips.append((dataset.clips[index].name, [np.asarray(lr) for lr, _ in pairs],
                          [np.asarray(hr) for _, hr in pairs]))

        for engine in engines:
            engine.warmup(*clips[0][1][0].shape[:2])
            per_clip = []
            for clip_name, lrs, hrs in clips:
                engine.reset()
                outputs, latencies = [], []
                for lr, hr in zip(lrs, hrs):
                    outputs.append(engine.upscale_rgb(lr)[: hr.shape[0], : hr.shape[1]])
                    latencies.append(engine.last_latency_ms)
                quality = [compute_sr_metrics_rgb_uint8(o, h, shave=args.scale) for o, h in zip(outputs, hrs)]
                lp = [lpips_distance(o, h, shave=args.scale) for o, h in zip(outputs, hrs)] if use_lpips else []
                per_clip.append({
                    "condition": condition, "model": engine.name, "clip": clip_name, "frames": len(outputs),
                    "psnr": float(np.mean([q[0] for q in quality])), "ssim": float(np.mean([q[1] for q in quality])),
                    "lpips": float(np.mean(lp)) if lp else None, **temporal_metrics(outputs, hrs),
                    "latency_ms": float(np.median(latencies)),
                })
            rows.extend(per_clip)
            avg = {k: float(np.mean([c[k] for c in per_clip])) for k in ("psnr", "ssim", "tof", "flicker", "latency_ms")}
            # stereo clips come as <clip>_L / <clip>_R: report how far the two eyes' quality drifts apart
            by_name = {c["clip"]: c for c in per_clip}
            gaps = [abs(c["psnr"] - by_name[c["clip"][:-2] + "_R"]["psnr"]) for c in per_clip
                    if c["clip"].endswith("_L") and c["clip"][:-2] + "_R" in by_name]
            avg["stereo_gap_db"] = float(np.mean(gaps)) if gaps else None
            avg["lpips"] = float(np.mean([c["lpips"] for c in per_clip])) if use_lpips else None
            rows.append({"condition": condition, "model": engine.name, "clip": "average",
                         "frames": sum(c["frames"] for c in per_clip), **avg})
            for c in per_clip:
                c.setdefault("stereo_gap_db", None)
            lp_text = f" LPIPS {avg['lpips']:.4f}" if use_lpips else ""
            print(f"{condition:6s} {engine.name:14s} PSNR {avg['psnr']:.2f} SSIM {avg['ssim']:.4f}{lp_text} "
                  f"tOF {avg['tof']:.3f} flicker {avg['flicker']:.2f} {avg['latency_ms']:.1f} ms/frame", flush=True)

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    root_name = Path(args.video_root).name
    tag = args.tag if args.tag is not None else ("" if root_name == "Vid4" else root_name)
    stem = "eval_video" + (f"_{tag}" if tag else "")
    keys = list(rows[-1].keys())
    with (out_dir / f"{stem}.csv").open("w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=keys)
        writer.writeheader()
        writer.writerows(rows)
    (out_dir / f"{stem}.json").write_text(json.dumps({"video_root": root_name, "lpips": use_lpips, "rows": rows},
                                                     indent=2))

    lines = []
    for condition in args.conditions:
        lines += [f"**{root_name} x{args.scale}, {condition} input** (average of {len(dataset)} clips)", "",
                  "| Model | PSNR | SSIM | LPIPS | tOF | Flicker | L/R gap dB | ms/frame |",
                  "|---|---|---|---|---|---|---|---|"]
        for r in (r for r in rows if r["condition"] == condition and r["clip"] == "average"):
            lp = f"{r['lpips']:.4f}" if r["lpips"] is not None else "-"
            gap = f"{r['stereo_gap_db']:.3f}" if r.get("stereo_gap_db") is not None else "-"
            lines.append(f"| {r['model']} | {r['psnr']:.2f} | {r['ssim']:.4f} | {lp} | {r['tof']:.3f} | "
                         f"{r['flicker']:.2f} | {gap} | {r['latency_ms']:.1f} |")
        lines.append("")
    (out_dir / f"{stem}.md").write_text("\n".join(lines))
    print("\n".join(lines))


if __name__ == "__main__":
    main()
