"""Temporal-consistency metrics for video SR (report: temporal stability / flicker).

tOF      mean end-point difference between the optical flow of the output video and of the
         ground-truth video (TecoGAN, Chu et al. 2020). Measures whether motion is preserved.
flicker  mean |(SR_t - SR_t-1) - (GT_t - GT_t-1)| in 0-255 units: frame-to-frame change that the
         reference does not have, i.e. visible shimmer / flicker.
Lower is better for both.
"""

import cv2
import numpy as np


def _flow(previous_rgb: np.ndarray, current_rgb: np.ndarray) -> np.ndarray:
    previous = cv2.cvtColor(previous_rgb, cv2.COLOR_RGB2GRAY)
    current = cv2.cvtColor(current_rgb, cv2.COLOR_RGB2GRAY)
    return cv2.calcOpticalFlowFarneback(previous, current, None, 0.5, 3, 15, 3, 5, 1.2, 0)


def temporal_metrics(outputs: list[np.ndarray], references: list[np.ndarray]) -> dict[str, float]:
    """outputs / references: lists of HWC uint8 RGB frames of the same clip."""
    tof, flicker = [], []
    for t in range(1, len(outputs)):
        flow_out = _flow(outputs[t - 1], outputs[t])
        flow_ref = _flow(references[t - 1], references[t])
        tof.append(float(np.linalg.norm(flow_out - flow_ref, axis=-1).mean()))
        change_out = outputs[t].astype(np.float32) - outputs[t - 1]
        change_ref = references[t].astype(np.float32) - references[t - 1]
        flicker.append(float(np.abs(change_out - change_ref).mean()))
    return {"tof": float(np.mean(tof)) if tof else 0.0, "flicker": float(np.mean(flicker)) if flicker else 0.0}
