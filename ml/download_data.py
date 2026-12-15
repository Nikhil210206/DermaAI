"""Prepare the DermaAI v2 datasets in ml/data (git-ignored).

1. SkinDisNet and PAD-UFES-20: Mendeley Data asks for a human check, so download
   them in a browser ("Download All" on each page) and put the zips, unopened,
   in ml/data/archives. Then:
       python ml/download_data.py mendeley     # verify checksums and unpack
2. DermNet is downloaded from Kaggle:
       python ml/download_data.py dermnet
3. Imagenette (everyday non-skin photos, only for testing the photo guard):
       python ml/download_data.py imagenette

Sources and licences (non-commercial use, credit required):
  SkinDisNet   https://data.mendeley.com/datasets/yj3md44hxg/2        CC BY-NC 4.0
  PAD-UFES-20  https://data.mendeley.com/datasets/zr7vgbcyr2/1        CC BY 4.0
  DermNet      https://www.kaggle.com/datasets/shubhamgoel27/dermnet  CC BY-NC-ND 4.0
  Imagenette   https://github.com/fastai/imagenette (subset of ImageNet; non-commercial research)
"""
import hashlib
import os
import shutil
import sys
import tarfile
import urllib.request
import zipfile
from pathlib import Path

DATA = Path(__file__).resolve().parent / "data"
ARCHIVES = DATA / "archives"

# (dataset folder, filename, sha256 published by Mendeley Data)
FILES = [
    ("skindisnet", "SkinDisNet_2.zip", "7367d2d63d3df9dfafd8f09529c078cfb758ad314760865982f632fe356f7428"),
    ("skindisnet", "SkinDisNet.zip", "dc51a058a1a001418a2413367fa19078058b19a9aa667e5b41b4f936967c3e90"),
    ("pad_ufes_20", "imgs_part_1.zip", "0ab44f60938bf57445e12f518a8878954cc734e6b0aec6d01194e2d26b4b2dca"),
    ("pad_ufes_20", "imgs_part_2.zip", "e2d9a3cbd58e823f5ae33163c48643e7d1b54ae3f9e145f01f8e9f16a363a60b"),
    ("pad_ufes_20", "imgs_part_3.zip", "ecc4ef10143a43e1d01cb736773148607a78b530417eb76f2c38ad24bf5d0d2c"),
    ("pad_ufes_20", "metadata.csv", "14d145235cedb022548257acb0d84dcd949e2c916f65d2baa7c38ed5339e9527"),
]


def sha256(path):
    digest = hashlib.sha256()
    with open(path, "rb") as f:
        while chunk := f.read(1 << 20):
            digest.update(chunk)
    return digest.hexdigest()


def unbundle():
    """Pull the known files out of any 'Download All' zip placed in ARCHIVES."""
    wanted = {name: ARCHIVES / folder / name for folder, name, _ in FILES}
    for bundle in ARCHIVES.glob("*.zip"):
        if bundle.name in wanted:  # a single file was downloaded, not a bundle
            wanted[bundle.name].parent.mkdir(parents=True, exist_ok=True)
            shutil.move(bundle, wanted[bundle.name])
            continue
        with zipfile.ZipFile(bundle) as z:
            for member in z.infolist():
                dest = wanted.get(Path(member.filename).name)
                if dest and not dest.exists():
                    dest.parent.mkdir(parents=True, exist_ok=True)
                    partial = dest.with_suffix(dest.suffix + ".part")
                    with z.open(member) as src, open(partial, "wb") as out:
                        shutil.copyfileobj(src, out, 1 << 20)
                    partial.replace(dest)
                    print(f"found {dest.name} in {bundle.name}", flush=True)


def mendeley():
    ARCHIVES.mkdir(parents=True, exist_ok=True)
    unbundle()
    missing = []
    for folder, name, digest in FILES:
        archive = ARCHIVES / folder / name
        out = DATA / folder / archive.stem
        if (out / ".extracted").exists():
            continue
        if not archive.exists():
            missing.append(f"{folder}/{name}")
            continue
        if sha256(archive) != digest:
            raise SystemExit(f"Checksum mismatch for {archive}. Delete it and download it again.")
        if archive.suffix == ".zip":
            with zipfile.ZipFile(archive) as z:
                z.extractall(out)
            (out / ".extracted").touch()
        else:
            (DATA / folder).mkdir(parents=True, exist_ok=True)
            shutil.copy(archive, DATA / folder / name)
        print(f"{folder}/{name}: checksum OK, ready", flush=True)
    if missing:
        raise SystemExit("Still missing: " + ", ".join(missing) + f"\n{__doc__}")


IMAGENETTE_URL = "https://s3.amazonaws.com/fast-ai-imageclas/imagenette2-160.tgz"
IMAGENETTE_SHA256 = "64d0c4859f35a461889e0147755a999a48b49bf38a7e0f9bd27003f10db02fe5"


def imagenette():
    archive = ARCHIVES / "imagenette" / "imagenette2-160.tgz"
    archive.parent.mkdir(parents=True, exist_ok=True)
    if not archive.exists():
        urllib.request.urlretrieve(IMAGENETTE_URL, archive)
    if sha256(archive) != IMAGENETTE_SHA256:
        archive.unlink()
        raise SystemExit("Imagenette checksum mismatch; deleted it. Run the command again.")
    with tarfile.open(archive) as t:
        t.extractall(DATA / "imagenette", filter="data")
    print("Imagenette: checksum OK, ready", flush=True)


def dermnet():
    os.environ.setdefault("KAGGLEHUB_CACHE", str(DATA / "kagglehub"))
    import kagglehub
    print("DermNet:", kagglehub.dataset_download("shubhamgoel27/dermnet"), flush=True)


if __name__ == "__main__":
    steps = {"mendeley": mendeley, "dermnet": dermnet, "imagenette": imagenette}
    if len(sys.argv) != 2 or sys.argv[1] not in steps:
        raise SystemExit(__doc__)
    steps[sys.argv[1]]()
