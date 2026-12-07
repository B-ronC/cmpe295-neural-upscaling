"""Inference API used by every consumer of the SR model (demo apps, VR client, evaluation).

    from inference import load_engine
    engine = load_engine("../weights/fast_x2.pt")      # or "bicubic_x2"
    sr_bgr = engine.upscale_bgr(frame_bgr)               # OpenCV frame in, OpenCV frame out
    left_sr, right_sr = engine.upscale_stereo(left_bgr, right_bgr)
"""

from inference.engine import BicubicEngine, SREngine, load_engine

__all__ = ["SREngine", "BicubicEngine", "load_engine"]
