"""SREngine: model-agnostic super-resolution inference (report: "Super-Resolution Inference Design").

Hides the model architecture, device selection, pre/post-processing and timing
behind a small API so the capture / display / VR side never touches PyTorch.
"""

import re
import time
from pathlib import Path

import cv2
import numpy as np
import torch

from utils.checkpoint import load_bundle
from utils.trainer import pick_device


def preprocess(frames_rgb: list[np.ndarray], device: torch.device, dtype: torch.dtype) -> torch.Tensor:
    """List of HWC uint8 RGB frames (same size) -> NCHW float tensor in [0, 1] on device."""
    batch = np.ascontiguousarray(np.stack(frames_rgb, axis=0))
    # Synchronous copy: a non_blocking copy from pageable memory can read `batch` after it has been
    # freed on MPS, which produced occasional corrupted frames.
    tensor = torch.from_numpy(batch).to(device)
    return tensor.permute(0, 3, 1, 2).to(dtype).div_(255.0)


def postprocess(tensor: torch.Tensor) -> list[np.ndarray]:
    """NCHW float tensor in [0, 1] -> list of HWC uint8 RGB frames (clamped, rounded)."""
    array = tensor.clamp_(0.0, 1.0).mul_(255.0).round_().to(torch.uint8).permute(0, 2, 3, 1).cpu().numpy()
    return list(array)


class _EngineBase:
    name: str = "engine"
    scale: int = 2

    def __init__(self) -> None:
        self.last_latency_ms = 0.0

    # --- subclasses implement this ---------------------------------------------------------
    def _upscale_rgb_batch(self, frames_rgb: list[np.ndarray]) -> list[np.ndarray]:
        raise NotImplementedError

    # --- public API --------------------------------------------------------------------------
    def upscale_rgb_batch(self, frames_rgb: list[np.ndarray]) -> list[np.ndarray]:
        start = time.perf_counter()
        outputs = self._upscale_rgb_batch(frames_rgb)
        self.last_latency_ms = (time.perf_counter() - start) * 1000.0
        return outputs

    def upscale_rgb(self, frame_rgb: np.ndarray) -> np.ndarray:
        return self.upscale_rgb_batch([frame_rgb])[0]

    def upscale_bgr(self, frame_bgr: np.ndarray) -> np.ndarray:
        rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        return cv2.cvtColor(self.upscale_rgb(rgb), cv2.COLOR_RGB2BGR)

    def upscale_stereo(self, left_bgr: np.ndarray, right_bgr: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Both eyes go through the model in ONE batch: identical weights, timing and numerics,
        which keeps the two views consistent (report: Stereo Frame Processing)."""
        if left_bgr.shape != right_bgr.shape:
            raise ValueError(f"Stereo frames must match: {left_bgr.shape} vs {right_bgr.shape}")
        rgb = [cv2.cvtColor(frame, cv2.COLOR_BGR2RGB) for frame in (left_bgr, right_bgr)]
        left, right = self.upscale_rgb_batch(rgb)
        return cv2.cvtColor(left, cv2.COLOR_RGB2BGR), cv2.cvtColor(right, cv2.COLOR_RGB2BGR)

    def warmup(self, height: int = 240, width: int = 320, iterations: int = 3) -> None:
        dummy = np.zeros((height, width, 3), dtype=np.uint8)
        for _ in range(iterations):
            self.upscale_rgb(dummy)

    def reset(self) -> None:
        """Clear temporal state (only recurrent engines have any)."""

    def describe(self) -> dict:
        return {"name": self.name, "scale": self.scale}


class SREngine(_EngineBase):
    """Neural SR model loaded from a bundle produced by train.py (weights/<name>.pt)."""

    def __init__(self, model_path: str | Path, device: str = "auto", half: bool | None = None):
        super().__init__()
        self.device = pick_device(device)
        model, info = load_bundle(model_path, map_location="cpu")

        # fp16 is a clear win on CUDA; on MPS/CPU fp32 is safer and often as fast for small nets.
        self.half = (self.device.type == "cuda") if half is None else half
        self.dtype = torch.float16 if self.half else torch.float32

        if hasattr(model, "reparameterize"):
            model.reparameterize()  # fold multi-branch training blocks into single convs (exact, faster)
        self.model = model.to(self.device, dtype=self.dtype).eval()
        self.info = info
        self.name = info.get("name", Path(model_path).stem)
        self.scale = int(info["scale"])
        self.model_path = str(model_path)
        self.recurrent = bool(getattr(model, "is_recurrent", False))
        self._state = None
        self._state_key = None

    def reset(self) -> None:
        """Forget temporal state (call on a scene cut, a new video, or a new still image)."""
        self._state = None
        self._state_key = None

    @torch.inference_mode()
    def _upscale_rgb_batch(self, frames_rgb: list[np.ndarray]) -> list[np.ndarray]:
        tensor = preprocess(frames_rgb, self.device, self.dtype)
        if self.recurrent:
            # One hidden state per batch slot, so stereo left/right each keep their own history.
            key = tuple(tensor.shape)
            if key != self._state_key:
                self._state, self._state_key = None, key
            output, self._state = self.model.step(tensor, self._state)
        else:
            output = self.model(tensor)
        return postprocess(output.float())  # .cpu() inside synchronises the device, so timing is honest

    def describe(self) -> dict:
        return {
            "name": self.name,
            "arch": self.info.get("arch"),
            "scale": self.scale,
            "device": str(self.device),
            "half": self.half,
            "params": sum(p.numel() for p in self.model.parameters()),
            "recurrent": self.recurrent,
            "description": self.info.get("description", ""),
            "trained_metrics": self.info.get("metrics", {}),
        }


class BicubicEngine(_EngineBase):
    """Traditional-upscaling baseline with the same API (report: Comparison Baselines)."""

    def __init__(self, scale: int = 2):
        super().__init__()
        self.scale = scale
        self.name = f"bicubic_x{scale}"

    def _upscale_rgb_batch(self, frames_rgb: list[np.ndarray]) -> list[np.ndarray]:
        return [
            cv2.resize(frame, (frame.shape[1] * self.scale, frame.shape[0] * self.scale), interpolation=cv2.INTER_CUBIC)
            for frame in frames_rgb
        ]


def load_engine(spec: str, device: str = "auto", half: bool | None = None) -> _EngineBase:
    """'bicubic_x2' / 'bicubic_x4' -> BicubicEngine, otherwise a path to a model bundle."""
    match = re.fullmatch(r"bicubic(?:_x(\d))?", spec)
    if match:
        return BicubicEngine(int(match.group(1) or 2))
    return SREngine(spec, device=device, half=half)
