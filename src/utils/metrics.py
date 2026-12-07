"""Image-quality metrics following the standard SR benchmark protocol.

PSNR / SSIM are computed on the luminance (Y) channel of YCbCr (ITU-R BT.601,
as in MATLAB rgb2ycbcr), with `shave` pixels removed from every border.
"""

import numpy as np
from skimage.metrics import peak_signal_noise_ratio, structural_similarity


def y_channel(image: np.ndarray) -> np.ndarray:
    """CHW RGB float in [0, 1] -> HW luminance in [0, 1] (BT.601, studio range)."""
    return (16.0 + 65.481 * image[0] + 128.553 * image[1] + 24.966 * image[2]) / 255.0


def _shave(image: np.ndarray, shave: int) -> np.ndarray:
    return image[shave:-shave, shave:-shave] if shave > 0 else image


def compute_sr_metrics(prediction: np.ndarray, target: np.ndarray, shave: int = 0) -> tuple[float, float]:
    """prediction / target: CHW RGB float arrays in [0, 1]. Returns (PSNR dB, SSIM)."""
    prediction = np.clip(prediction, 0.0, 1.0)
    target = np.clip(target, 0.0, 1.0)

    # Quantise like a saved 8-bit image so numbers match what is displayed.
    prediction = np.round(prediction * 255.0) / 255.0

    pred_y = _shave(y_channel(prediction), shave)
    target_y = _shave(y_channel(target), shave)

    psnr = peak_signal_noise_ratio(target_y, pred_y, data_range=1.0)
    ssim = structural_similarity(target_y, pred_y, data_range=1.0, gaussian_weights=True, sigma=1.5,
                                 use_sample_covariance=False)
    return float(psnr), float(ssim)


def compute_sr_metrics_rgb_uint8(prediction: np.ndarray, target: np.ndarray, shave: int = 0) -> tuple[float, float]:
    """prediction / target: HWC RGB uint8 arrays."""
    pred = prediction.astype(np.float32).transpose(2, 0, 1) / 255.0
    tgt = target.astype(np.float32).transpose(2, 0, 1) / 255.0
    return compute_sr_metrics(pred, tgt, shave)
