"""Build the model-zoo index and pick models for a requirement.

Usage (from src/):
    python model_zoo.py build      # after evaluate.py, evaluate_video.py and benchmark.py
    python model_zoo.py list
    python model_zoo.py select --scale 2 --budget-ms 11.1 --size 640x360 --stereo --priority quality
    python model_zoo.py select --scale 2 --budget-ms 33.3 --size 320x240 --priority robust --device cpu
    python model_zoo.py recommend  # requirement table for the report -> ../results/model_selection.md
"""

import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

from inference.zoo import DEFAULT_ZOO, load_zoo, select_models
from utils.checkpoint import load_bundle

WEIGHTS = Path("../weights")
RESULTS = Path("../results")

# Typical requirements from the report: headset refresh rates, webcam teleop, offline evaluation.
SCENARIOS = [
    ("VR headset 90 Hz, stereo, 2x", 2, 11.1, (640, 360), True, "quality"),
    ("VR headset 72 Hz, stereo, 2x", 2, 13.9, (640, 480), True, "quality"),
    ("Teleop webcam 30 FPS, stereo, 2x, noisy stream", 2, 33.3, (640, 360), True, "robust"),
    ("Teleop webcam 30 FPS, mono, 2x, temporal stability", 2, 33.3, (320, 240), False, "temporal"),
    ("Robot head camera to VR, stereo 30 FPS, 2x (HIW-500 style)", 2, 33.3, (320, 240), True, "teleop"),
    ("Live 30 FPS, mono, 4x", 4, 33.3, (320, 240), False, "quality"),
    ("Offline evaluation, 2x (2 s per frame)", 2, 2000.0, (960, 540), False, "quality"),
    ("Offline evaluation, 4x (2 s per frame)", 4, 2000.0, (480, 270), False, "quality"),
]


def fit_latency(rows: list[dict]) -> dict:
    """Least-squares fit ms = a + b * megapixels per (model, device) from benchmark rows."""
    groups = defaultdict(list)
    for row in rows:
        width, height = (int(v) for v in row["input"].split("x"))
        groups[(row["model"], row["device"])].append((width * height * row["frames_per_call"] / 1e6, row["mean_ms"]))
    fits = defaultdict(dict)
    for (model, device), points in groups.items():
        x, y = np.array(points).T
        b, a = np.polyfit(x, y, 1) if len(points) > 1 else (y[0] / x[0], 0.0)
        fits[model][device] = {"a_ms": round(float(max(a, 0.0)), 3), "b_ms_per_mp": round(float(b), 3),
                               "points": len(points)}
    return fits


def build() -> None:
    latency = {}
    for path in [RESULTS / "benchmark.json", RESULTS / "cpu" / "benchmark.json"]:
        if path.exists():
            for model, fits in fit_latency(json.loads(path.read_text())["results"]).items():
                latency.setdefault(model, {}).update(fits)

    quality = defaultdict(dict)
    if (RESULTS / "eval.json").exists():
        summary = json.loads((RESULTS / "eval.json").read_text())["summary"]
        for condition, key in (("clean", "clean_psnr"), ("stream", "stream_psnr")):
            rows = [s for s in summary if s["condition"] == condition and s["dataset"] == "Urban100"]
            for s in rows:
                quality[s["model"]][key] = round(s["psnr"], 3)
                if condition == "clean" and s.get("lpips") is not None:
                    quality[s["model"]]["clean_lpips"] = round(s["lpips"], 4)
        for s in summary:  # robot teleoperation stills (HIW-500), if evaluated
            if s["dataset"] == "HIW":
                quality[s["model"]][f"teleop_{s['condition']}_psnr"] = round(s["psnr"], 3)
            if s["dataset"] == "ActionNet":  # different robot and camera: cross-robot generalisation
                quality[s["model"]][f"actionnet_{s['condition']}_psnr"] = round(s["psnr"], 3)
    teleop_video = RESULTS / "eval_video_HIW_stereo.json"
    if teleop_video.exists():
        for row in json.loads(teleop_video.read_text())["rows"]:
            if row["clip"] == "average" and row["condition"] == "stream":
                quality[row["model"]].update(teleop_video_psnr=round(row["psnr"], 3),
                                             teleop_stereo_gap_db=round(row.get("stereo_gap_db") or 0, 4))
    crossrobot_video = RESULTS / "eval_video_ActionNet.json"
    if crossrobot_video.exists():
        for row in json.loads(crossrobot_video.read_text())["rows"]:
            if row["clip"] == "average" and row["condition"] == "stream":
                quality[row["model"]]["actionnet_video_psnr"] = round(row["psnr"], 3)
    if (RESULTS / "eval_video.json").exists():
        for row in json.loads((RESULTS / "eval_video.json").read_text())["rows"]:
            if row["clip"] == "average" and row["condition"] == "clean":
                quality[row["model"]].update(video_psnr=round(row["psnr"], 3), video_flicker=round(row["flicker"], 3),
                                             video_tof=round(row["tof"], 4))

    models = []
    for path in sorted(WEIGHTS.glob("*.pt")):
        model, info = load_bundle(path)
        if hasattr(model, "reparameterize"):
            model.reparameterize()  # report deployed (fused) size
        params = sum(p.numel() for p in model.parameters())
        models.append({
            "name": info["name"], "file": f"weights/{path.name}", "description": info.get("description", ""),
            "arch": info["arch"], "scale": info["scale"], "params": params,
            "recurrent": info["arch"] == "recurrent_sr",
            "quality": quality.get(info["name"], {}), "latency": latency.get(info["name"], {}),
        })
    for scale in sorted({m["scale"] for m in models}):  # bicubic baseline as the last-resort fallback
        name = f"bicubic_x{scale}"
        models.append({"name": name, "file": name, "description": "Traditional bicubic interpolation baseline.",
                       "arch": "bicubic", "scale": scale, "params": 0, "recurrent": False,
                       "quality": quality.get(name, {}), "latency": latency.get(name, {})})
    DEFAULT_ZOO.write_text(json.dumps({"version": 1, "metric_notes": {
        "clean_psnr": "Urban100, bicubic LR (dB)", "stream_psnr": "Urban100, blur+noise+JPEG LR (dB)",
        "video_flicker": "Vid4 mean |dSR - dGT| (lower is better)",
        "teleop_stream_psnr": "HIW-500 head-camera stills, blur+noise+JPEG LR (dB)",
        "teleop_video_psnr": "HIW-500 stereo clips, degraded stream (dB)",
        "actionnet_video_psnr": "Fourier ActionNet head-camera clips, degraded stream (dB): cross-robot test", "latency": "ms = a + b * input megapixels per call"},
        "models": models}, indent=2))
    print(f"Wrote {DEFAULT_ZOO} with {len(models)} entries")


def list_models() -> None:
    zoo = load_zoo()
    print(f"{'name':14s} {'scale':>5s} {'params':>9s}  clean  stream  flicker  description")
    for m in zoo["models"]:
        q = m["quality"]
        print(f"{m['name']:14s} {m['scale']:>5d} {m['params']:>9,d}  {q.get('clean_psnr', 0):5.2f}  "
              f"{q.get('stream_psnr', 0):5.2f}  {q.get('video_flicker') or 0:7.2f}  {m['description'][:60]}")


def recommend() -> None:
    zoo = load_zoo()
    lines = ["| Requirement | Budget | Input per eye | Device | Selected model (predicted ms) | Fallback chain |",
             "|---|---|---|---|---|---|"]
    for device in sorted({d for m in zoo["models"] for d in m["latency"]}):
        for label, scale, budget, size, stereo, priority in SCENARIOS:
            chain = select_models(scale, budget, size, stereo, device, priority, zoo=zoo)
            first = f"**{chain[0]['name']}** ({chain[0]['predicted_ms']:.1f})" if chain else "none fits"
            rest = " -> ".join(c["name"] for c in chain[1:]) or "-"
            lines.append(f"| {label} | {budget} ms | {size[0]}x{size[1]} | {device} | {first} | {rest} |")
    text = "\n".join(lines) + "\n"
    (RESULTS / "model_selection.md").write_text(text)
    print(text)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("command", choices=["build", "list", "select", "recommend"])
    parser.add_argument("--scale", type=int, default=2)
    parser.add_argument("--budget-ms", type=float, default=33.3)
    parser.add_argument("--size", default="640x360", help="low-res input per eye, WxH")
    parser.add_argument("--stereo", action="store_true")
    parser.add_argument("--device", default="mps")
    parser.add_argument("--priority", default="quality", choices=["quality", "robust", "temporal", "teleop", "speed"])
    args = parser.parse_args()

    if args.command == "build":
        build()
    elif args.command == "list":
        list_models()
    elif args.command == "recommend":
        recommend()
    else:
        size = tuple(int(v) for v in args.size.lower().split("x"))
        chain = select_models(args.scale, args.budget_ms, size, args.stereo, args.device, args.priority)
        if not chain:
            print("No model fits this budget; use bicubic or lower the resolution.")
        for i, c in enumerate(chain):
            print(f"{'selected' if i == 0 else 'fallback':9s} {c['name']:14s} {c['predicted_ms']:7.2f} ms"
                  f"{'' if c['latency_exact'] else ' (estimated)'}  {c['description']}")


if __name__ == "__main__":
    main()
