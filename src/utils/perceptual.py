"""LPIPS perceptual distance (Zhang et al., 2018), lower is better.

PSNR/SSIM reward blur; LPIPS correlates better with what a viewer perceives as sharp and natural,
and the report lists it as an image-quality metric. Optional: returns None if `lpips` is missing.
"""

import numpy as np
import torch

_MODEL = None
_DEVICE = None


def _load():
    global _MODEL, _DEVICE
    if _MODEL is None:
        import lpips  # pip install lpips (downloads AlexNet weights on first use)

        _DEVICE = torch.device("cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available()
                               else "cpu")
        _MODEL = lpips.LPIPS(net="alex", verbose=False).to(_DEVICE).eval()
    return _MODEL


def lpips_available() -> bool:
    try:
        _load()
        return True
    except Exception:  # noqa: BLE001
        return False


@torch.no_grad()
def lpips_distance(prediction_rgb: np.ndarray, target_rgb: np.ndarray, shave: int = 0) -> float | None:
    """HWC uint8 RGB arrays -> LPIPS distance, or None if lpips is not installed."""
    try:
        model = _load()
    except Exception:  # noqa: BLE001
        return None
    if shave:
        prediction_rgb = prediction_rgb[shave:-shave, shave:-shave]
        target_rgb = target_rgb[shave:-shave, shave:-shave]

    def to_tensor(image: np.ndarray) -> torch.Tensor:
        tensor = torch.from_numpy(np.ascontiguousarray(image)).permute(2, 0, 1)[None].float() / 127.5 - 1.0
        return tensor.to(_DEVICE)

    return float(model(to_tensor(prediction_rgb), to_tensor(target_rgb)).item())
