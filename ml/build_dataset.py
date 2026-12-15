"""Combine the three datasets into one clean, leak-free dataset.

    python ml/build_dataset.py

Writes
  ml/splits.csv             one row per photo: path, class, source, group, split (in git)
  ml/data/cache/images.npy  all photos as uint8 RGB, CACHE_SIZE px, same row order (not in git)

Rules
  - exact copies are dropped; a photo filed under two classes is dropped completely
  - SkinDisNet and PAD-UFES-20 are grouped by patient
  - DermNet has no patient IDs, so similar photos of one disease are clustered together
  - a group is only ever in one split (about 70% train, 15% val, 15% test)
  - any DermNet photo that still closely resembles a held-out one is marked "unused"
A first version only grouped near-identical photos. The same patients then appeared in
train and val, and DermNet accuracy looked better than it was.
"""
import hashlib
import os
import re
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")
import numpy as np
import pandas as pd
from PIL import Image, ImageOps
from scipy.cluster.hierarchy import fcluster, linkage
from scipy.spatial.distance import squareform
from sklearn.model_selection import StratifiedGroupKFold

from classes import CLASSES, DERMNET_DIR, PAD_LABELS, SKINDISNET_LABELS, dermnet_class

ML = Path(__file__).resolve().parent
DATA = ML / "data"
CACHE = DATA / "cache"
CACHE_SIZE = 264
SEED = 42
CLUSTER = 0.45    # average cosine similarity that joins two clusters
LOOK_ALIKE = 0.70  # more similar than this across splits: probably the same patient
NEIGHBOUR_BONUS = 0.15  # filenames within 3 numbers of each other are often one patient


def list_photos():
    rows = []
    for p in sorted(DERMNET_DIR.rglob("*.jpg")):
        label = dermnet_class(p)
        if label:
            rows.append((p, label, "dermnet", None, p.stem.rstrip("0123456789-")))

    root = DATA / "skindisnet/SkinDisNet_2"
    for r in pd.read_csv(root / "SkinDisNet_Metadata.csv").itertuples():
        if r.Diagnosis in SKINDISNET_LABELS:
            p = root / "Preprocessed" / r.Folder_name / f"{r.Image_id}.jpg"
            rows.append((p, SKINDISNET_LABELS[r.Diagnosis], "skindisnet", f"sdn_{r.Patient_id}", r.Diagnosis))

    on_disk = {p.name: p for p in (DATA / "pad_ufes_20").rglob("*.png")}
    for r in pd.read_csv(DATA / "pad_ufes_20/metadata.csv").itertuples():
        rows.append((on_disk[r.img_id], PAD_LABELS[r.diagnostic], "pad", f"pad_{r.patient_id}", r.diagnostic))
    return pd.DataFrame(rows, columns=["path", "label", "source", "group", "detail"])


def load(path):
    img = ImageOps.exif_transpose(Image.open(path)).convert("RGB")
    return np.asarray(img.resize((CACHE_SIZE, CACHE_SIZE), Image.BILINEAR))


def embed(images):
    import tensorflow as tf
    net = tf.keras.applications.EfficientNetB1(include_top=False, pooling="avg", weights="imagenet",
                                               input_shape=(240, 240, 3))
    out = [net(tf.image.resize(images[i:i + 64].astype("float32"), (240, 240)), training=False).numpy()
           for i in range(0, len(images), 64)]
    return np.concatenate(out)


def dermnet_similarity(df, images):
    """Similarity between DermNet photos of the same class (-1 for different classes)."""
    z = embed(images)
    z = z - z.mean(0)  # centre, so "generic photo of skin" does not count as similar
    z /= np.linalg.norm(z, axis=1, keepdims=True)
    series = pd.factorize(df.detail)[0]
    number = np.array([int((re.search(r"(\d+)$", Path(p).stem) or [0, -99])[1]) for p in df.path])
    near = (series[:, None] == series) & (np.abs(number[:, None] - number) <= 3)
    label = pd.factorize(df.label)[0]
    return np.where(label[:, None] == label, np.clip(z @ z.T + NEIGHBOUR_BONUS * near, -1, 1), -1)


def cluster(sim, labels):
    groups, offset = np.zeros(len(sim), int), 0
    for name in np.unique(labels):
        i = np.flatnonzero(labels == name)
        dist = 1 - sim[np.ix_(i, i)]
        dist = np.clip((dist + dist.T) / 2, 0, 2)
        np.fill_diagonal(dist, 0)
        found = fcluster(linkage(squareform(dist, checks=False), "average"), 1 - CLUSTER, "distance")
        groups[i] = found + offset
        offset += found.max()
    return groups


def balanced_split(df, tries=100):
    """70/15/15 by group. Large groups can leave a class with few held-out photos, so try
    several random splits and keep the most even one, judged on photo counts only."""
    strata = df.label + "|" + df.source
    best, best_gap = None, np.inf
    for seed in range(SEED, SEED + tries):
        folds = np.zeros(len(df), int)
        for k, (_, part) in enumerate(StratifiedGroupKFold(20, shuffle=True, random_state=seed)
                                      .split(df, strata, df.group)):
            folds[part] = k
        split = np.select([folds < 3, folds < 6], ["test", "val"], "train")
        share = pd.crosstab(strata, split, normalize="index")
        gap = (share[["test", "val"]] - 0.15).abs().to_numpy().max()
        if gap < best_gap:
            best, best_gap = split, gap
            print(f"  seed {seed}: held-out shares within {gap:.1%} of 15%", flush=True)
    return best


def drop_look_alikes(split, sim):
    """Protect test first, then val: drop photos that resemble a held-out one."""
    split = split.copy()
    close = sim > LOOK_ALIKE
    split[(split == "val") & close[:, split == "test"].any(1)] = "unused"
    split[(split == "train") & close[:, (split == "test") | (split == "val")].any(1)] = "unused"
    return split


def main():
    df = list_photos()
    print("listed", len(df))
    with ThreadPoolExecutor(16) as pool:
        df["md5"] = list(pool.map(lambda p: hashlib.md5(Path(p).read_bytes()).hexdigest(), df.path))
    conflict = df.groupby("md5").label.transform("nunique") > 1
    df = df[~conflict].drop_duplicates("md5").reset_index(drop=True)
    print(f"dropped {conflict.sum()} with conflicting labels; {len(df)} unique photos left")

    with ThreadPoolExecutor(16) as pool:
        images = np.stack(list(pool.map(load, df.path)))
    dn = np.flatnonzero(df.source == "dermnet")
    sim = dermnet_similarity(df.iloc[dn], images[dn])
    clusters = cluster(sim, df.label.to_numpy()[dn])
    df.loc[dn, "group"] = [f"dn_{g}" for g in clusters]
    print(f"DermNet: {len(dn)} photos -> {clusters.max()} groups, largest {np.bincount(clusters).max()}")

    df["split"] = balanced_split(df)
    df.loc[dn, "split"] = drop_look_alikes(df.split.to_numpy(dtype=object)[dn], sim)
    assert (df[df.split != "unused"].groupby("group").split.nunique() == 1).all(), "a group is in two splits"
    assert set(df.label) == set(CLASSES)

    CACHE.mkdir(parents=True, exist_ok=True)
    np.save(CACHE / "images.npy", images)
    df["path"] = [Path(p).relative_to(DATA).as_posix() for p in df.path]
    df[["path", "label", "source", "detail", "group", "split", "md5"]].to_csv(
        ML / "splits.csv", index=False, lineterminator="\n")
    print(pd.crosstab(df.label, [df.source, df.split]).reindex(CLASSES).to_string())
    print(df.split.value_counts().to_dict())


if __name__ == "__main__":
    main()
