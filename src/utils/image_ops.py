from pathlib import Path

import numpy as np
import torch
import torchvision.transforms.functional as TF
from PIL import Image

IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg", ".bmp", ".tiff", ".tif"}


def list_image_files(directory: str) -> list[str]:
    path = Path(directory)
    if not path.is_dir():
        raise FileNotFoundError(f"Image directory not found: {path}")
    return sorted(str(file) for file in path.iterdir() if file.suffix.lower() in IMAGE_EXTENSIONS)


def load_rgb_image(path: str) -> Image.Image:
    return Image.open(path).convert("RGB")


def to_tensor(image: Image.Image) -> torch.Tensor:
    return TF.to_tensor(image).float()


def make_lr_image(hr_image: Image.Image, scale: int) -> Image.Image:
    width, height = hr_image.size
    lr_size = (width // scale, height // scale)
    return hr_image.resize(lr_size, Image.BICUBIC)


def modcrop(image: Image.Image, scale: int) -> Image.Image:
    """Crop so that width and height are divisible by `scale` (standard SR evaluation protocol)."""
    width, height = image.size
    return image.crop((0, 0, width - width % scale, height - height % scale))


def ensure_min_size(image: Image.Image, min_size: int) -> Image.Image:
    width, height = image.size
    shortest_side = min(width, height)

    if shortest_side >= min_size:
        return image

    resize_ratio = min_size / shortest_side
    new_size = (int(round(width * resize_ratio)), int(round(height * resize_ratio)))
    return image.resize(new_size, Image.BICUBIC)


def pil_to_float(image: Image.Image) -> np.ndarray:
    """PIL RGB -> float32 HWC array in [0, 1]."""
    return np.asarray(image, dtype=np.float32) / 255.0


def float_to_pil(array: np.ndarray) -> Image.Image:
    """float HWC array in [0, 1] -> PIL RGB."""
    return Image.fromarray((np.clip(array, 0.0, 1.0) * 255.0 + 0.5).astype(np.uint8))
