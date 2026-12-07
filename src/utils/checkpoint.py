"""Self-contained model bundles: one .pt file holds architecture, scale and weights.

The inference engine only needs this file, so a model can be swapped by
changing a path in a config (report: "Model Storage Design").
"""

from pathlib import Path

import torch
import torch.nn as nn

from models import build_model

BUNDLE_VERSION = 1


def save_bundle(path: str | Path, model: nn.Module, model_cfg: dict, name: str, metrics: dict | None = None,
                description: str = "") -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    state_dict = {key: value.detach().cpu() for key, value in model.state_dict().items()}
    torch.save(
        {
            "bundle_version": BUNDLE_VERSION,
            "name": name,
            "description": description,
            "arch": model_cfg["arch"],
            "scale": int(model_cfg["scale"]),
            "kwargs": dict(model_cfg.get("kwargs") or {}),
            "metrics": metrics or {},
            "state_dict": state_dict,
        },
        path,
    )
    return path


def load_bundle(path: str | Path, map_location: str = "cpu") -> tuple[nn.Module, dict]:
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"Model file not found: {path}")
    try:
        bundle = torch.load(path, map_location=map_location, weights_only=True)
    except Exception as error:  # corrupt / wrong file -> clear message (report: model-loading errors)
        raise RuntimeError(f"Could not load model bundle {path}: {error}") from error

    model = build_model(bundle["arch"], bundle["scale"], **bundle.get("kwargs", {}))
    model.load_state_dict(bundle["state_dict"])
    model.eval()
    info = {key: value for key, value in bundle.items() if key != "state_dict"}
    return model, info
