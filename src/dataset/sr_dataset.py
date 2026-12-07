import random
from pathlib import Path

import torch
from PIL import Image, ImageOps
from torch.utils.data import Dataset

from utils.degradations import STREAM_PRESET, DegradationConfig, apply_brightness, degrade, degrade_deterministic
from utils.image_ops import ensure_min_size, list_image_files, load_rgb_image, make_lr_image, modcrop, to_tensor


class SRTrainDataset(Dataset):
    """Random HR crops + on-the-fly degradation.

    Each epoch visits every HR image `repeats` times with a fresh random crop,
    flip / rotation and degradation, so small datasets still give varied batches.
    """

    def __init__(
        self,
        hr_dir: str | list[str],
        scale: int = 4,
        crop_size: int = 96,
        repeats: int = 20,
        degradation: dict | DegradationConfig | None = None,
        cache_images: bool = True,
    ):
        hr_dirs = [hr_dir] if isinstance(hr_dir, str) else list(hr_dir)
        self.hr_paths = [path for directory in hr_dirs for path in list_image_files(directory)]
        if not self.hr_paths:
            raise ValueError(f"No training images found in {hr_dirs}")

        self.scale = scale
        self.crop_size = crop_size - crop_size % scale
        self.repeats = repeats
        self.degradation = (
            degradation if isinstance(degradation, DegradationConfig) else DegradationConfig.from_dict(degradation)
        )
        self._cache: dict[int, Image.Image] | None = {} if cache_images else None

    def __len__(self) -> int:
        return len(self.hr_paths) * self.repeats

    def _load(self, image_index: int) -> Image.Image:
        if self._cache is not None and image_index in self._cache:
            return self._cache[image_index]
        image = ensure_min_size(load_rgb_image(self.hr_paths[image_index]), self.crop_size)
        if self._cache is not None:
            self._cache[image_index] = image
        return image

    def __getitem__(self, index: int) -> dict[str, torch.Tensor]:
        hr_image = self._load(index % len(self.hr_paths))

        width, height = hr_image.size
        left = random.randint(0, width - self.crop_size)
        top = random.randint(0, height - self.crop_size)
        hr_crop = hr_image.crop((left, top, left + self.crop_size, top + self.crop_size))

        if random.random() < 0.5:
            hr_crop = ImageOps.mirror(hr_crop)
        if random.random() < 0.5:
            hr_crop = ImageOps.flip(hr_crop)
        if random.random() < 0.5:
            hr_crop = hr_crop.transpose(Image.Transpose.ROTATE_90)

        hr_crop = apply_brightness(hr_crop, self.degradation)
        lr_crop = degrade(hr_crop, self.scale, self.degradation)

        return {"pixel_values": to_tensor(lr_crop), "labels": to_tensor(hr_crop)}


class SREvalDataset(Dataset):
    """Full-image evaluation pairs.

    If `lr_dir` is given, LR images are read from disk (e.g. official Set5 LRbicx4).
    Otherwise HR images are mod-cropped and LR is generated with bicubic downscaling,
    which is the standard benchmark protocol.
    """

    def __init__(self, hr_dir: str, lr_dir: str | None = None, scale: int = 4, degradation: dict | str | None = None):
        self.hr_paths = list_image_files(hr_dir)
        self.lr_paths = list_image_files(lr_dir) if lr_dir else None
        self.scale = scale
        if degradation == "stream":
            degradation = STREAM_PRESET
        self.degradation = DegradationConfig.from_dict(degradation) if degradation else None

        if self.lr_paths is not None and len(self.hr_paths) != len(self.lr_paths):
            raise ValueError("HR and LR datasets must contain the same number of images.")

    def __len__(self) -> int:
        return len(self.hr_paths)

    def get_pil_pair(self, index: int) -> tuple[Image.Image, Image.Image]:
        hr_image = modcrop(load_rgb_image(self.hr_paths[index]), self.scale)
        if self.lr_paths is not None:
            lr_image = load_rgb_image(self.lr_paths[index])
        elif self.degradation is not None:
            lr_image = degrade_deterministic(hr_image, self.scale, self.degradation, seed=index)
        else:
            lr_image = make_lr_image(hr_image, self.scale)
        return lr_image, hr_image

    def __getitem__(self, index: int) -> dict[str, torch.Tensor]:
        lr_image, hr_image = self.get_pil_pair(index)
        return {"pixel_values": to_tensor(lr_image), "labels": to_tensor(hr_image)}


class VideoClipTrainDataset(Dataset):
    """Short consecutive-frame clips (e.g. Vimeo-90k triplets: <root>/<id>/im1.png..imN.png).

    The same crop, flip / rotation and degradation *parameters* are used for every frame of a clip
    (noise is still drawn per frame), so the model learns from realistic, temporally consistent input.
    Returns pixel_values (T, 3, h, w) and labels (T, 3, h*s, w*s).
    """

    def __init__(self, root: str | list[str], scale: int = 2, crop_size: int = 128, degradation: dict | None = None,
                 frames: int = 3):
        roots = [root] if isinstance(root, str) else list(root)
        self.clips = sorted(p for r in roots for p in Path(r).iterdir() if p.is_dir())
        if not self.clips:
            raise ValueError(f"No clips found in {roots}")
        self.scale = scale
        self.crop_size = crop_size - crop_size % scale
        self.frames = frames
        self.degradation = DegradationConfig.from_dict(degradation)

    def __len__(self) -> int:
        return len(self.clips)

    def __getitem__(self, index: int) -> dict[str, torch.Tensor]:
        paths = sorted(self.clips[index].glob("*.png"))[: self.frames]
        images = [load_rgb_image(str(p)) for p in paths]
        width, height = images[0].size
        left = random.randint(0, width - self.crop_size)
        top = random.randint(0, height - self.crop_size)
        flips = [random.random() < 0.5 for _ in range(3)]
        reverse = random.random() < 0.5  # play the clip backwards: more motion variety
        seed = random.randint(0, 2**31 - 1)

        lr_frames, hr_frames = [], []
        for image in images[::-1] if reverse else images:
            crop = image.crop((left, top, left + self.crop_size, top + self.crop_size))
            if flips[0]:
                crop = ImageOps.mirror(crop)
            if flips[1]:
                crop = ImageOps.flip(crop)
            if flips[2]:
                crop = crop.transpose(Image.Transpose.ROTATE_90)
            state = random.getstate()
            random.seed(seed)  # identical degradation parameters for every frame of this clip
            crop = apply_brightness(crop, self.degradation)
            lr = degrade(crop, self.scale, self.degradation)
            random.setstate(state)
            lr_frames.append(to_tensor(lr))
            hr_frames.append(to_tensor(crop))
        return {"pixel_values": torch.stack(lr_frames), "labels": torch.stack(hr_frames)}


class VideoEvalDataset(Dataset):
    """Benchmark video clips (e.g. Vid4: <root>/<clip>/*.png). LR is bicubic-downscaled GT."""

    def __init__(self, root: str, scale: int = 2, max_frames: int | None = None, clips: list[str] | None = None):
        self.clips = sorted(p for p in Path(root).iterdir() if p.is_dir() and (clips is None or p.name in clips))
        self.scale = scale
        self.max_frames = max_frames

    def __len__(self) -> int:
        return len(self.clips)

    def frames(self, index: int) -> list[tuple[Image.Image, Image.Image]]:
        paths = sorted(self.clips[index].glob("*.png"))[: self.max_frames]
        pairs = []
        for path in paths:
            hr = modcrop(load_rgb_image(str(path)), self.scale)
            pairs.append((make_lr_image(hr, self.scale), hr))
        return pairs

    def __getitem__(self, index: int) -> dict[str, torch.Tensor]:
        pairs = self.frames(index)
        return {"pixel_values": torch.stack([to_tensor(lr) for lr, _ in pairs]),
                "labels": torch.stack([to_tensor(hr) for _, hr in pairs])}
