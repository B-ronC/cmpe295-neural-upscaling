"""Apply a trained model to an image, a folder of images, or a video.

Usage (from src/):
    python upscale.py --model ../weights/fast_x2.pt --input photo.png --output photo_x2.png
    python upscale.py --model ../weights/quality_x2.pt --input frames/ --output frames_sr/
    python upscale.py --model ../weights/fast_x2.pt --input clip.mp4 --output clip_sr.mp4 --compare

--compare writes [bicubic | SR] side by side so the improvement is easy to see.
"""

import argparse
from pathlib import Path

import cv2
import numpy as np

from inference import BicubicEngine, load_engine
from utils.image_ops import IMAGE_EXTENSIONS

VIDEO_EXTENSIONS = {".mp4", ".avi", ".mov", ".mkv"}


def label(image: np.ndarray, text: str) -> np.ndarray:
    image = image.copy()
    cv2.putText(image, text, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 0), 4, cv2.LINE_AA)
    cv2.putText(image, text, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2, cv2.LINE_AA)
    return image


def process_frame(engine, bicubic, frame_bgr: np.ndarray, compare: bool) -> np.ndarray:
    sr = engine.upscale_bgr(frame_bgr)
    if not compare:
        return sr
    return np.hstack([label(bicubic.upscale_bgr(frame_bgr), "Bicubic"), label(sr, engine.name)])


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--model", required=True, help="Model bundle path or 'bicubic_x2'")
    parser.add_argument("--input", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--compare", action="store_true")
    parser.add_argument("--device", default="auto")
    args = parser.parse_args()

    engine = load_engine(args.model, device=args.device)
    bicubic = BicubicEngine(engine.scale)
    source, target = Path(args.input), Path(args.output)

    if source.is_dir():
        target.mkdir(parents=True, exist_ok=True)
        files = sorted(p for p in source.iterdir() if p.suffix.lower() in IMAGE_EXTENSIONS)
        for path in files:
            cv2.imwrite(str(target / path.name), process_frame(engine, bicubic, cv2.imread(str(path)), args.compare))
        print(f"Upscaled {len(files)} images -> {target}")

    elif source.suffix.lower() in VIDEO_EXTENSIONS:
        capture = cv2.VideoCapture(str(source))
        if not capture.isOpened():
            raise RuntimeError(f"Could not open video {source}")
        fps = capture.get(cv2.CAP_PROP_FPS) or 30.0
        writer, count, latencies = None, 0, []
        while True:
            ok, frame = capture.read()
            if not ok:
                break
            out = process_frame(engine, bicubic, frame, args.compare)
            latencies.append(engine.last_latency_ms)
            if writer is None:
                target.parent.mkdir(parents=True, exist_ok=True)
                writer = cv2.VideoWriter(str(target), cv2.VideoWriter_fourcc(*"mp4v"), fps, (out.shape[1], out.shape[0]))
            writer.write(out)
            count += 1
        capture.release()
        if writer is not None:
            writer.release()
        print(f"Upscaled {count} frames -> {target} (median model latency {np.median(latencies):.1f} ms)")

    else:
        image = cv2.imread(str(source))
        if image is None:
            raise RuntimeError(f"Could not read image {source}")
        target.parent.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(target), process_frame(engine, bicubic, image, args.compare))
        print(f"{image.shape[1]}x{image.shape[0]} -> x{engine.scale} saved to {target} ({engine.last_latency_ms:.1f} ms)")


if __name__ == "__main__":
    main()
