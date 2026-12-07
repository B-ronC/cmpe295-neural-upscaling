"""Builds robot-teleoperation train and test sets.

HIW-500 head-camera videos (stereo, AV1) give training frames, training triplets and held-out stereo
test clips. ActionNet head-camera videos give test clips only. Decoding AV1 needs `pip install av`.

    python prepare_teleop.py                    # HIW-500 videos from ../data/_dl/hiw500/
    python prepare_teleop.py --only actionnet   # ActionNet rgb.mp4 files from ../data/_dl/actionnet/
"""

import argparse
import random
from pathlib import Path

import cv2
import numpy as np

CUT_THRESHOLD = 35.0  # mean abs difference (0-255) between consecutive frames that we treat as a cut


def read_frames(path: Path, every: int = 1, limit: int | None = None):
    """Yield (index, RGB frame) from a video. AV1 via PyAV, everything else via OpenCV."""
    try:
        import av

        container = av.open(str(path))
        stream = container.streams.video[0]
        stream.thread_type = "AUTO"
        for index, frame in enumerate(container.decode(stream)):
            if limit is not None and index >= limit:
                break
            if index % every == 0:
                yield index, frame.to_ndarray(format="rgb24")
        container.close()
        return
    except ImportError:
        pass
    capture = cv2.VideoCapture(str(path))
    index = 0
    while limit is None or index < limit:
        ok, frame = capture.read()
        if not ok:
            break
        if index % every == 0:
            yield index, cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        index += 1
    capture.release()


def split_eyes(frame: np.ndarray, stereo: bool) -> list[tuple[str, np.ndarray]]:
    if not stereo:
        return [("M", frame)]
    half = frame.shape[1] // 2
    return [("L", frame[:, :half]), ("R", frame[:, half:half * 2])]


def is_cut(a: np.ndarray, b: np.ndarray) -> bool:
    small = lambda x: cv2.resize(x, (80, 60), interpolation=cv2.INTER_AREA).astype(np.float32)  # noqa: E731
    return float(np.abs(small(a) - small(b)).mean()) > CUT_THRESHOLD


def save(path: Path, rgb: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(path), cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR))


def collect_train(path: Path, tag: str, stereo: bool, data_root: Path, frame_every: int, triplet_every: int,
                  max_frames: int) -> tuple[int, int]:
    """Single frames every `frame_every` frames; a 3-frame triplet starting every `triplet_every` frames."""
    window: list[np.ndarray] = []
    n_frames = n_triplets = 0
    for index, frame in read_frames(path, limit=max_frames):
        window = (window + [frame])[-3:]
        if index % frame_every == 0:
            for eye, image in split_eyes(frame, stereo):
                save(data_root / "train" / "teleop_frames" / f"{tag}_{index:06d}_{eye}.png", image)
                n_frames += 1
        if index % triplet_every == 2 and len(window) == 3 and not any(is_cut(window[i], window[i + 1]) for i in range(2)):
            for eye_index, _ in enumerate(split_eyes(frame, stereo)):
                folder = data_root / "train_video" / "teleop" / f"{tag}_{index:06d}_{eye_index}"
                for t, f in enumerate(window, 1):
                    save(folder / f"im{t}.png", split_eyes(f, stereo)[eye_index][1])
                n_triplets += 1
    return n_frames, n_triplets


def collect_test(path: Path, name: str, stereo: bool, data_root: Path, clips: int, clip_len: int,
                 still_every: int, max_frames: int, clip_every: int = 300) -> tuple[int, int]:
    """Up to `clips` cut-free clips of `clip_len` frames (one starting every `clip_every` frames),
    plus still frames (left eye) every `still_every` frames. Streams the video: low memory."""
    video_root = data_root / "test_video" / name
    n_clips = n_still = 0
    segment: list[np.ndarray] = []
    for index, frame in read_frames(path, limit=max_frames):
        if stereo and index % still_every == 0:
            save(data_root / "test" / "HIW" / "HR" / f"hiw_{index:06d}.png", split_eyes(frame, True)[0][1])
            n_still += 1
        if n_clips < clips and index % clip_every == 0:
            segment = []
        if n_clips < clips and len(segment) < clip_len:
            segment.append(frame)
            if len(segment) == clip_len:
                if not any(is_cut(segment[i], segment[i + 1]) for i in range(clip_len - 1)):
                    for t, f in enumerate(segment):
                        for eye, image in split_eyes(f, stereo):
                            suffix = f"_{eye}" if stereo else ""
                            save(video_root / f"clip{n_clips:02d}{suffix}" / f"{t:03d}.png", image)
                    n_clips += 1
                segment = [None] * clip_len  # wait for the next clip start
    return n_clips, n_still


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data-root", default="../data")
    parser.add_argument("--test-file", default="chunk-001_file-000.mp4", help="HIW file held out for testing")
    parser.add_argument("--max-frames", type=int, default=9000, help="frames read per training file (5 min)")
    parser.add_argument("--only", choices=["hiw", "actionnet"], default=None, help="prepare only one source")
    parser.add_argument("--actionnet-test", type=int, default=12, help="ActionNet episodes held out as test clips")
    parser.add_argument("--actionnet-train", action="store_true", help="also add the other ActionNet episodes to training")
    args = parser.parse_args()
    random.seed(0)

    data_root = Path(args.data_root)
    hiw_dir = data_root / "_dl" / "hiw500"
    for path in (sorted(hiw_dir.glob("*.mp4")) if args.only != "actionnet" else []):
        if path.name == args.test_file:
            clips, stills = collect_test(path, "HIW_stereo", True, data_root, clips=6, clip_len=30, still_every=150,
                                         max_frames=args.max_frames, clip_every=600)
            print(f"[test]  {path.name}: {clips} stereo clips, {stills} still frames")
        else:
            frames, triplets = collect_train(path, f"hiw_{path.stem}", True, data_root, frame_every=30,
                                             triplet_every=20, max_frames=args.max_frames)
            print(f"[train] {path.name}: {frames} frames, {triplets} triplets")

    if args.only == "hiw":
        return
    actionnet = sorted((data_root / "_dl" / "actionnet").glob("**/top/rgb.mp4"))
    if not actionnet:
        return
    # Test-only by default: a different robot (Fourier GR1) and camera than HIW-500, so this is a
    # cross-robot check of the teleop models. Episodes are evenly spaced over the archive.
    picks = [actionnet[i] for i in np.linspace(0, len(actionnet) - 1, min(args.actionnet_test, len(actionnet))).astype(int)]
    for k, path in enumerate(picks):
        clip_root = data_root / "test_video" / "ActionNet"
        collect_test(path, "ActionNet", False, data_root, clips=1, clip_len=30, still_every=10**9,
                     max_frames=900, clip_every=10**9)
        if (clip_root / "clip00").exists():
            (clip_root / "clip00").rename(clip_root / f"ep{k:02d}")
        # one still frame per episode, from the middle of the clip
        still = sorted((clip_root / f"ep{k:02d}").glob("*.png"))
        if still:
            target = data_root / "test" / "ActionNet" / "HR" / f"actionnet_{k:02d}.png"
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(still[len(still) // 2].read_bytes())
    print(f"[ActionNet] {len(list((data_root / 'test_video' / 'ActionNet').glob('ep*')))} test clips "
          f"from {len(actionnet)} episodes (test only)")
    if args.actionnet_train:
        frames = triplets = 0
        for path in (p for p in actionnet if p not in picks):
            f, t = collect_train(path, f"an_{path.parent.parent.name}", False, data_root, frame_every=45,
                                 triplet_every=30, max_frames=args.max_frames)
            frames, triplets = frames + f, triplets + t
        print(f"[ActionNet] training data: {frames} frames, {triplets} triplets")

if __name__ == "__main__":
    main()
