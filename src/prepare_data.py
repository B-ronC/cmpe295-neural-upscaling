"""Downloads and prepares the general SR datasets into ../data/.

    python prepare_data.py                  # everything, about 5.5 GB
    python prepare_data.py --minimal        # small sets only, about 0.7 GB
    python prepare_data.py --no-download    # use archives already in ../data/_dl/
"""

import argparse
import io
import shutil
import tarfile
import urllib.request
import zipfile
from pathlib import Path

from PIL import Image

HF = "https://huggingface.co/datasets"
SOURCES = {
    "DIV2K_valid_HR.zip": "http://data.vision.ee.ethz.ch/cvl/DIV2K/DIV2K_valid_HR.zip",
    "Set5_HR.tar.gz": f"{HF}/eugenesiow/Set5/resolve/main/data/Set5_HR.tar.gz",
    "Set14_HR.tar.gz": f"{HF}/eugenesiow/Set14/resolve/main/data/Set14_HR.tar.gz",
    "BSD100_HR.tar.gz": f"{HF}/eugenesiow/BSD100/resolve/main/data/BSD100_HR.tar.gz",
    "Urban100_HR.tar.gz": f"{HF}/eugenesiow/Urban100/resolve/main/data/Urban100_HR.tar.gz",
    "Vid4.zip": f"{HF}/Iceclear/REDS4/resolve/main/Vid4.zip",
}
LARGE_SOURCES = {
    "DIV2K_train_HR.zip": "http://data.vision.ee.ethz.ch/cvl/DIV2K/DIV2K_train_HR.zip",
    **{f"vimeo_train-{i:05d}.parquet": f"{HF}/bijinc/vimeo-90k-mini/resolve/main/data/train-{i:05d}-of-00013.parquet"
       for i in range(3)},
}


def download(download_dir: Path, sources: dict) -> None:
    download_dir.mkdir(parents=True, exist_ok=True)
    for filename, url in sources.items():
        target = download_dir / filename
        if target.exists():
            continue
        print(f"Downloading {url}")
        urllib.request.urlretrieve(url, target)


def extract_benchmarks(download_dir: Path, data_root: Path, raw_dir: Path) -> None:
    for name in ("Set5", "Set14", "BSD100", "Urban100"):
        archive_path = download_dir / f"{name}_HR.tar.gz"
        target = data_root / "test" / name / "HR"
        if not archive_path.exists() or target.exists():
            continue
        print(f"Extracting {name} ...")
        with tarfile.open(archive_path) as archive:
            archive.extractall(raw_dir, filter="data")
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.move(str(raw_dir / f"{name}_HR"), target)


def extract_zip_dir(archive_path: Path, raw_dir: Path, inner: str) -> Path | None:
    if not archive_path.exists():
        return None
    if not (raw_dir / inner).exists():
        print(f"Extracting {archive_path.name} ...")
        with zipfile.ZipFile(archive_path) as archive:
            archive.extractall(raw_dir)
    return raw_dir / inner


def prepare_vid4(raw_dir: Path, data_root: Path) -> None:
    target = data_root / "test_video" / "Vid4"
    source = raw_dir / "Vid4" / "GT"
    if target.exists() or not source.exists():
        return
    shutil.copytree(source, target)
    print(f"Vid4 clips: {sorted(p.name for p in target.iterdir())}")


def prepare_vimeo(download_dir: Path, data_root: Path) -> None:
    shards = sorted(download_dir.glob("vimeo_train-*.parquet"))
    target = data_root / "train_video" / "vimeo"
    if not shards or (target.exists() and any(target.iterdir())):
        return
    try:
        import pyarrow.parquet as pq
    except Exception as error:  # noqa: BLE001
        print(f"Skipping Vimeo ({error}). Install pyarrow to prepare the temporal training set.")
        return
    count = 0
    for shard in shards:
        table = pq.read_table(shard, columns=["im1", "im2", "im3", "sequence_id"]).to_pylist()
        for row in table:
            folder = target / f"{count:05d}"
            folder.mkdir(parents=True, exist_ok=True)
            for key in ("im1", "im2", "im3"):
                Image.open(io.BytesIO(row[key]["bytes"])).convert("RGB").save(folder / f"{key}.png")
            count += 1
    print(f"Wrote {count} Vimeo triplets to {target}")


def crop_subimages(source_dir: Path, target_dir: Path, crop: int = 480, step: int = 240) -> None:
    if target_dir.exists() and any(target_dir.iterdir()):
        print(f"{target_dir} already prepared")
        return
    target_dir.mkdir(parents=True, exist_ok=True)
    count = 0
    for path in sorted(source_dir.glob("*.png")):
        image = Image.open(path).convert("RGB")
        width, height = image.size
        for top in range(0, height - crop + 1, step):
            for left in range(0, width - crop + 1, step):
                image.crop((left, top, left + crop, top + crop)).save(target_dir / f"{path.stem}_{top}_{left}.png")
                count += 1
    print(f"Wrote {count} sub-images to {target_dir}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data-root", default="../data")
    parser.add_argument("--no-download", action="store_true")
    parser.add_argument("--minimal", action="store_true", help="Skip DIV2K train (3.5 GB) and Vimeo (1.4 GB)")
    args = parser.parse_args()

    data_root = Path(args.data_root)
    download_dir, raw_dir = data_root / "_dl", data_root / "_raw"
    raw_dir.mkdir(parents=True, exist_ok=True)
    if not args.no_download:
        download(download_dir, SOURCES if args.minimal else {**SOURCES, **LARGE_SOURCES})

    extract_benchmarks(download_dir, data_root, raw_dir)
    valid = extract_zip_dir(download_dir / "DIV2K_valid_HR.zip", raw_dir, "DIV2K_valid_HR")
    if valid:
        crop_subimages(valid, data_root / "train" / "DIV2K_sub")
    train = extract_zip_dir(download_dir / "DIV2K_train_HR.zip", raw_dir, "DIV2K_train_HR")
    if train:
        crop_subimages(train, data_root / "train" / "DIV2K_train_sub", step=480)
    extract_zip_dir(download_dir / "Vid4.zip", raw_dir, "Vid4")
    prepare_vid4(raw_dir, data_root)
    prepare_vimeo(download_dir, data_root)


if __name__ == "__main__":
    main()
