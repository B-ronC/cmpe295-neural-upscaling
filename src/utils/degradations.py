"""Synthetic degradations used to build (low-quality input, high-quality target) training pairs.

Implements the "Training Data Design" section of the report: downscaling plus,
with configurable probability, blur (optics / motion), sensor noise, JPEG
compression (video encoding / streaming) and brightness changes (lighting).
"""

import io
import random
from dataclasses import dataclass

import numpy as np
from PIL import Image, ImageEnhance, ImageFilter


@dataclass
class DegradationConfig:
    blur_prob: float = 0.0
    blur_sigma: tuple[float, float] = (0.2, 1.2)
    noise_prob: float = 0.0
    noise_sigma: tuple[float, float] = (1.0, 8.0)  # in 0-255 units
    jpeg_prob: float = 0.0
    jpeg_quality: tuple[int, int] = (60, 95)
    brightness_prob: float = 0.0
    brightness_range: tuple[float, float] = (0.8, 1.2)

    @classmethod
    def from_dict(cls, data: dict | None) -> "DegradationConfig":
        if not data:
            return cls()
        values = {key: tuple(value) if isinstance(value, list) else value for key, value in data.items()}
        return cls(**values)


def apply_brightness(hr_image: Image.Image, cfg: DegradationConfig) -> Image.Image:
    """Lighting change is applied to the *target* too: the model should keep it, not undo it."""
    if random.random() < cfg.brightness_prob:
        factor = random.uniform(*cfg.brightness_range)
        hr_image = ImageEnhance.Brightness(hr_image).enhance(factor)
    return hr_image


def degrade(hr_image: Image.Image, scale: int, cfg: DegradationConfig) -> Image.Image:
    """HR PIL image -> degraded LR PIL image of size (W // scale, H // scale)."""
    image = hr_image

    if random.random() < cfg.blur_prob:
        image = image.filter(ImageFilter.GaussianBlur(radius=random.uniform(*cfg.blur_sigma)))

    width, height = image.size
    image = image.resize((width // scale, height // scale), Image.BICUBIC)

    if random.random() < cfg.noise_prob:
        sigma = random.uniform(*cfg.noise_sigma)
        array = np.asarray(image, dtype=np.float32)
        array = array + np.random.normal(0.0, sigma, array.shape).astype(np.float32)
        image = Image.fromarray(np.clip(array, 0, 255).astype(np.uint8))

    if random.random() < cfg.jpeg_prob:
        buffer = io.BytesIO()
        image.save(buffer, format="JPEG", quality=random.randint(*cfg.jpeg_quality))
        buffer.seek(0)
        image = Image.open(buffer).convert("RGB")

    return image


# Fixed, reproducible "teleoperation stream" degradation used for the degraded benchmark:
# optical blur + sensor noise + video-encoding loss, all at moderate strength.
STREAM_PRESET = {
    "blur_prob": 1.0, "blur_sigma": [1.0, 1.0],
    "noise_prob": 1.0, "noise_sigma": [5.0, 5.0],
    "jpeg_prob": 1.0, "jpeg_quality": [60, 60],
}


def degrade_deterministic(hr_image: Image.Image, scale: int, cfg: DegradationConfig, seed: int) -> Image.Image:
    """Same as degrade() but reproducible (fixed random + numpy seeds), for benchmarks."""
    py_state, np_state = random.getstate(), np.random.get_state()
    random.seed(seed)
    np.random.seed(seed)
    try:
        return degrade(hr_image, scale, cfg)
    finally:
        random.setstate(py_state)
        np.random.set_state(np_state)
