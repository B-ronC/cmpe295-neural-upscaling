"""Selects the best model for a requirement.

weights/zoo.json stores each model's quality and a latency fit per device.
select_models() returns the best model that fits the budget, followed by faster fallbacks.

    chain = select_models(scale=2, budget_ms=11.1, input_size=(640, 360), stereo=True,
                          device="mps", priority="quality")

Priorities: quality, robust, temporal, teleop and speed.
"""

from __future__ import annotations

import json
from pathlib import Path

DEFAULT_ZOO = Path(__file__).resolve().parents[2] / "weights" / "zoo.json"


def load_zoo(path: str | Path = DEFAULT_ZOO) -> dict:
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"{path} not found: run `python model_zoo.py build` in src/ first")
    return json.loads(path.read_text())


def predict_latency_ms(entry: dict, device: str, megapixels: float) -> tuple[float, bool]:
    """Returns (predicted ms per call, exact) - exact=False when this device was never benchmarked
    and the slowest measured device is used as a conservative estimate."""
    latency = entry.get("latency", {})
    if device in latency:
        fit = latency[device]
        return fit["a_ms"] + fit["b_ms_per_mp"] * megapixels, True
    if not latency:
        return float("inf"), False
    return max(f["a_ms"] + f["b_ms_per_mp"] * megapixels for f in latency.values()), False


def _score(entry: dict, priority: str) -> tuple:
    q = entry.get("quality", {})
    if priority == "robust":
        return (q.get("stream_psnr") or 0.0,)
    if priority == "temporal":
        flicker = q.get("video_flicker")
        return (-(flicker if flicker is not None else 99.0), q.get("video_psnr") or 0.0)
    if priority == "teleop":
        return (q.get("teleop_stream_psnr") or q.get("stream_psnr") or 0.0, q.get("teleop_video_psnr") or 0.0)
    if priority == "speed":
        return (0.0,)
    return (q.get("clean_psnr") or 0.0,)


def select_models(scale: int, budget_ms: float, input_size: tuple[int, int], stereo: bool = False,
                  device: str = "mps", priority: str = "quality", headroom: float = 0.8,
                  zoo: dict | None = None) -> list[dict]:
    """Rank the models that fit the budget. input_size = (width, height) of the LOW-res input per eye.

    The result is a fallback chain: best model first, then strictly faster alternatives, so the
    runtime can step down when the system is loaded. `headroom` keeps a margin for capture,
    pre/post-processing and display.
    """
    zoo = zoo or load_zoo()
    megapixels = input_size[0] * input_size[1] * (2 if stereo else 1) / 1e6
    candidates = []
    for entry in zoo["models"]:
        if entry["scale"] != scale:
            continue
        ms, exact = predict_latency_ms(entry, device, megapixels)
        candidates.append({**entry, "predicted_ms": round(ms, 2), "latency_exact": exact,
                           "fits": ms <= budget_ms * headroom})

    fitting = [c for c in candidates if c["fits"]]
    if priority == "speed":
        fitting.sort(key=lambda c: c["predicted_ms"])
        return fitting
    fitting.sort(key=lambda c: (_score(c, priority), -c["predicted_ms"]), reverse=True)

    chain: list[dict] = []
    for candidate in fitting:  # keep only models faster than everything already in the chain
        if not chain or candidate["predicted_ms"] < chain[-1]["predicted_ms"]:
            chain.append(candidate)
    return chain
