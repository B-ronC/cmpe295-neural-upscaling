"""Demo of our models in the style of SR_UI_demo.py.

The webcam scenario downscales each camera frame by 2 and enhances it.
The robot-vr scenario plays a stereo robot head-camera video, degrades it like a weak network link,
and enhances both eyes together.

    python test_ours_cam.py                          # webcam
    python test_ours_cam.py --scenario robot-vr      # robot head camera to VR
    python test_ours_cam.py --source clip.mp4 --headless --frames 120 --record out.mp4

Keys: m model, s SR on/off, n degradation on/off, d dev view, t metrics, r reset, q quit.
"""

import argparse
import contextlib
import os
import platform
import sys
import time
from pathlib import Path

import cv2
import numpy as np
from PIL import Image
from skimage.metrics import peak_signal_noise_ratio as psnr
from skimage.metrics import structural_similarity as ssim

HERE = Path(__file__).resolve().parent
REPO = HERE.parent
sys.path.insert(0, str(REPO / "src"))

from inference import BicubicEngine, SREngine  # noqa: E402
from utils.degradations import STREAM_PRESET, DegradationConfig, degrade_deterministic  # noqa: E402

TIER_ORDER = ["tiny", "fast", "balanced", "real", "teleop", "temporal", "quality"]
WINDOW_NAME = "Our SR models - demo"
MONO_PANEL = (640, 480)
STEREO_PANEL = (1280, 480)  # both eyes side by side, like a headset's left/right displays
DEFAULT_ROBOT_VIDEO = REPO / "data" / "_dl" / "hiw500" / "chunk-001_file-000.mp4"  # held-out HIW-500 file
STREAM_CFG = DegradationConfig.from_dict(STREAM_PRESET)


class RealESRGANEngine:
    """Optional wrapper so Real-ESRGAN (used in SR_UI_demo.py) can be compared side by side."""

    name = "Real-ESRGAN x2"
    scale = 2

    def __init__(self, model_path: Path):
        import torch
        from basicsr.archs.rrdbnet_arch import RRDBNet
        from realesrgan import RealESRGANer

        cuda = torch.cuda.is_available()
        model = RRDBNet(num_in_ch=3, num_out_ch=3, num_feat=64, num_block=23, num_grow_ch=32, scale=2)
        self.upsampler = RealESRGANer(scale=2, model_path=str(model_path), model=model, tile=200, tile_pad=10,
                                      pre_pad=0, half=cuda, device="cuda" if cuda else "cpu")
        self.last_latency_ms = 0.0

    def upscale_bgr(self, frame):
        start = time.perf_counter()
        with open(os.devnull, "w") as f, contextlib.redirect_stdout(f):
            out, _ = self.upsampler.enhance(frame, outscale=2)
        self.last_latency_ms = (time.perf_counter() - start) * 1000
        return out

    def upscale_stereo(self, left, right):
        start = time.perf_counter()
        out = (self.upscale_bgr(left), self.upscale_bgr(right))
        self.last_latency_ms = (time.perf_counter() - start) * 1000
        return out

    def reset(self):
        pass


def load_models() -> list:
    def tier(path: Path):
        prefix = path.stem.split("_")[0]
        return (TIER_ORDER.index(prefix) if prefix in TIER_ORDER else 99, path.stem)

    engines = []
    for path in sorted((REPO / "weights").glob("*_x2.pt"), key=tier):
        try:
            engines.append(SREngine(path))
        except Exception as error:  # noqa: BLE001 - a broken file should not stop the demo
            print(f"Skipping {path.name}: {error}")
    esrgan = HERE / "weights" / "RealESRGAN_x2plus.pth"
    if esrgan.exists():
        try:
            engines.append(RealESRGANEngine(esrgan))
        except ImportError:
            print("Real-ESRGAN weights found but basicsr/realesrgan are not installed; skipping it.")
    engines.append(BicubicEngine(2))
    return engines


def open_source(source: str, stereo: bool):
    if source.isdigit():
        backend = cv2.CAP_DSHOW if platform.system() == "Windows" else cv2.CAP_ANY
        cap = cv2.VideoCapture(int(source), backend)
        width = 1280 if stereo else 640  # a side-by-side stereo camera delivers both eyes in one frame
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
        if not cap.isOpened():
            raise RuntimeError(f"Could not open webcam {source} (check camera permission)")
        return cap
    cap = cv2.VideoCapture(source)
    if cap.isOpened() and cap.read()[0]:
        cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
        return cap
    cap.release()
    return PyAVCapture(source)  # e.g. AV1 (HIW-500) on OpenCV builds without an AV1 decoder


class PyAVCapture:
    """Minimal cv2.VideoCapture stand-in using PyAV (`pip install av`), for codecs OpenCV can't decode."""

    def __init__(self, path: str):
        try:
            import av
        except ImportError as error:
            raise RuntimeError(f"OpenCV can't decode {path}; `pip install av` to read it") from error
        self.container = av.open(path)
        stream = self.container.streams.video[0]
        stream.thread_type = "AUTO"
        self.frames = self.container.decode(stream)

    def read(self):
        try:
            return True, next(self.frames).to_ndarray(format="bgr24")
        except StopIteration:
            return False, None

    def release(self):
        self.container.close()


def put(img, text, y, color=(255, 255, 255), size=0.55, x=10):
    cv2.putText(img, text, (x, y), cv2.FONT_HERSHEY_SIMPLEX, size, (0, 0, 0), 3, cv2.LINE_AA)
    cv2.putText(img, text, (x, y), cv2.FONT_HERSHEY_SIMPLEX, size, color, 1, cv2.LINE_AA)


def degrade_stream(lr_free_frame: np.ndarray, seed: int) -> np.ndarray:
    """Full-res BGR eye -> low-res BGR eye with blur + noise + JPEG q60 (a low-bandwidth teleop link)."""
    rgb = Image.fromarray(cv2.cvtColor(lr_free_frame, cv2.COLOR_BGR2RGB))
    return cv2.cvtColor(np.asarray(degrade_deterministic(rgb, 2, STREAM_CFG, seed)), cv2.COLOR_RGB2BGR)


class Demo:
    def __init__(self, engines: list, start_model: str | None, stereo: bool, stream: bool):
        self.engines = engines
        names = [e.name for e in engines]
        self.index = names.index(start_model) if start_model in names else 0
        self.stereo = stereo
        self.stream = stream
        self.enabled = True
        self.dev_view = True
        self.show_metrics = True
        self.show_menu = False
        self.rects = {}
        self.prev = time.time()
        self.fps = 0.0
        self.count = 0

    @property
    def engine(self):
        return self.engines[self.index]

    def next_model(self):
        self.index = (self.index + 1) % len(self.engines)
        self.engine.reset()
        print(f"Model: {self.engine.name}")

    # ---- UI (same look as SR_UI_demo.py) ----------------------------------------------------
    def draw_menu(self, frame):
        h, w = frame.shape[:2]
        x1, y1 = w - 54, 12
        self.rects["cog"] = (x1, y1, x1 + 42, y1 + 42)
        cv2.rectangle(frame, (x1, y1), (x1 + 42, y1 + 42), (40, 40, 40), -1)
        cv2.rectangle(frame, (x1, y1), (x1 + 42, y1 + 42), (200, 200, 200), 1)
        cv2.putText(frame, "...", (x1 + 8, y1 + 30), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (255, 255, 255), 2)
        if not self.show_menu:
            return
        items = [("model", f"Model: {self.engine.name}"), ("sr", f"SR: {'ON' if self.enabled else 'OFF'}"),
                 ("stream", f"Stream degradation: {'ON' if self.stream else 'OFF'}"),
                 ("dev", f"Dev view: {'ON' if self.dev_view else 'OFF'}"),
                 ("metrics", f"Metrics: {'ON' if self.show_metrics else 'OFF'}")]
        mx1, my1 = w - 302, 62
        cv2.rectangle(frame, (mx1, my1), (w - 12, my1 + 20 + 45 * len(items)), (35, 35, 35), -1)
        cv2.rectangle(frame, (mx1, my1), (w - 12, my1 + 20 + 45 * len(items)), (220, 220, 220), 1)
        for i, (key, label) in enumerate(items):
            rect = (mx1 + 10, my1 + 12 + 45 * i, w - 22, my1 + 47 + 45 * i)
            self.rects[key] = rect
            cv2.rectangle(frame, rect[:2], rect[2:], (70, 70, 70), -1)
            cv2.putText(frame, label, (rect[0] + 8, rect[1] + 24), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)

    def on_mouse(self, event, x, y, flags, param):
        if event != cv2.EVENT_LBUTTONDOWN:
            return
        hit = lambda name: name in self.rects and self.rects[name][0] <= x <= self.rects[name][2] and \
            self.rects[name][1] <= y <= self.rects[name][3]  # noqa: E731
        if hit("cog"):
            self.show_menu = not self.show_menu
        elif self.show_menu:
            for key, action in (("model", self.next_model), ("sr", self.toggle("enabled")),
                                ("stream", self.toggle("stream")), ("dev", self.toggle("dev_view")),
                                ("metrics", self.toggle("show_metrics"))):
                if hit(key):
                    action()
                    break

    def toggle(self, attribute):
        return lambda: setattr(self, attribute, not getattr(self, attribute))

    def on_key(self, key) -> bool:
        if key in (ord("q"), 27):
            return False
        actions = {ord("m"): self.next_model, ord("s"): self.toggle("enabled"), ord("n"): self.toggle("stream"),
                   ord("d"): self.toggle("dev_view"), ord("t"): self.toggle("show_metrics"),
                   ord("r"): self.engine.reset}
        if key in actions:
            actions[key]()
        return True

    # ---- one frame ---------------------------------------------------------------------------
    def make_input(self, eye: np.ndarray) -> np.ndarray:
        """What arrives over the link: the eye at half resolution, optionally stream-degraded."""
        if self.stream:
            return degrade_stream(eye, seed=self.count)
        return cv2.resize(eye, (eye.shape[1] // 2, eye.shape[0] // 2), interpolation=cv2.INTER_AREA)

    def process(self, frame):
        self.count += 1
        if self.stereo:
            half = frame.shape[1] // 2
            eyes = [frame[:, :half], frame[:, half:half * 2]]
        else:
            eyes = [frame]
        eyes = [e[: e.shape[0] - e.shape[0] % 2, : e.shape[1] - e.shape[1] % 2] for e in eyes]
        inputs = [self.make_input(e) for e in eyes]

        engine = self.engine if self.enabled else self.engines[-1]  # last entry is bicubic
        if self.stereo:
            outputs = list(engine.upscale_stereo(inputs[0], inputs[1]))  # both eyes in one batch
        else:
            outputs = [engine.upscale_bgr(inputs[0])]
        outputs = [o[: e.shape[0], : e.shape[1]] for o, e in zip(outputs, eyes)]

        reference, enhanced, received = np.hstack(eyes), np.hstack(outputs), np.hstack(inputs)
        now = time.time()
        instant = 1.0 / max(now - self.prev, 1e-6)
        self.fps = 0.9 * self.fps + 0.1 * instant if self.fps else instant
        self.prev = now

        panel = STEREO_PANEL if self.stereo else MONO_PANEL
        sr_view = cv2.resize(enhanced, panel)
        label = engine.name if self.enabled else "SR OFF (bicubic)"
        put(sr_view, f"{label}  {'LEFT | RIGHT eye' if self.stereo else ''}", 30, size=0.7)
        if self.dev_view:
            in_view = cv2.resize(received, panel, interpolation=cv2.INTER_NEAREST)
            put(in_view, "Received (low-res" + (", degraded stream)" if self.stream else ")"), 30, size=0.7)
            # mono: side by side like SR_UI_demo; stereo: input on top, enhanced headset view below
            output = np.vstack([in_view, sr_view]) if self.stereo else np.hstack([in_view, sr_view])
        else:
            output = sr_view
        x0 = 10 if self.stereo else output.shape[1] - sr_view.shape[1] + 10
        y0 = output.shape[0] - sr_view.shape[0] + 60
        if self.show_metrics:
            p = psnr(reference, enhanced)
            s = ssim(cv2.cvtColor(reference, cv2.COLOR_BGR2GRAY), cv2.cvtColor(enhanced, cv2.COLOR_BGR2GRAY))
            put(output, f"FPS {self.fps:5.1f} | model {engine.last_latency_ms:6.1f} ms"
                        f"{' (both eyes)' if self.stereo else ''}", y0, (0, 255, 0), x=x0)
            put(output, f"PSNR {p:5.2f} dB | SSIM {s:.3f}  (vs. original camera frame)", y0 + 25, (0, 255, 0), x=x0)
        put(output, "[m] model  [s] SR  [n] stream  [d] dev view  [t] metrics  [q] quit", output.shape[0] - 12,
            (200, 200, 200), 0.45)
        self.draw_menu(output)
        return output


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--scenario", choices=["webcam", "robot-vr"], default="webcam")
    parser.add_argument("--source", default=None, help="webcam index or video file (robot-vr: HIW-500 test video)")
    parser.add_argument("--model", default=None, help="model to start with (webcam: fast_x2, robot-vr: teleop_x2)")
    parser.add_argument("--stereo", action="store_true", help="input is side-by-side stereo (implied by robot-vr)")
    parser.add_argument("--stream", action="store_true", help="degrade the input like a teleop stream (robot-vr: on)")
    parser.add_argument("--clean", action="store_true", help="robot-vr without stream degradation")
    parser.add_argument("--headless", action="store_true")
    parser.add_argument("--frames", type=int, default=None)
    parser.add_argument("--record", default=None)
    args = parser.parse_args()

    robot = args.scenario == "robot-vr"
    stereo = args.stereo or robot
    stream = (args.stream or robot) and not args.clean
    source = args.source or (str(DEFAULT_ROBOT_VIDEO) if robot else "0")
    if robot and args.source is None and not DEFAULT_ROBOT_VIDEO.exists():
        raise SystemExit(f"{DEFAULT_ROBOT_VIDEO} not found: download HIW-500 (see README, Robot teleoperation), or pass --source "
                         "<side-by-side stereo video or camera index>")

    engines = load_models()
    print("Scenario:", args.scenario, "| stereo:", stereo, "| stream degradation:", stream)
    print("Models:", ", ".join(e.name for e in engines))
    demo = Demo(engines, args.model or ("teleop_x2" if robot else "fast_x2"), stereo, stream)
    cap = open_source(source, stereo)
    writer = None
    if not args.headless:
        cv2.namedWindow(WINDOW_NAME)
        cv2.setMouseCallback(WINDOW_NAME, demo.on_mouse)

    if not args.headless:
        print("A window named '%s' is open. Press q in that window to quit." % WINDOW_NAME)
    count = 0
    try:
        while args.frames is None or count < args.frames:
            ok, frame = cap.read()
            if not ok:
                break
            output = demo.process(frame)
            count += 1
            if args.record:
                if writer is None:
                    writer = cv2.VideoWriter(args.record, cv2.VideoWriter_fourcc(*"mp4v"), 20,
                                             (output.shape[1], output.shape[0]))
                writer.write(output)
            if not args.headless:
                cv2.imshow(WINDOW_NAME, output)
                if not demo.on_key(cv2.waitKey(1) & 0xFF):
                    break
    except KeyboardInterrupt:  # Ctrl+C in the terminal: stop quietly
        pass

    cap.release()
    if writer is not None:
        writer.release()
    cv2.destroyAllWindows()
    print(f"Processed {count} frames with {demo.engine.name}, last model latency {demo.engine.last_latency_ms:.1f} ms, "
          f"display FPS {demo.fps:.1f}")


if __name__ == "__main__":
    main()
