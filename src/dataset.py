"""Shared image loading and validated split manifests."""
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
CLEAN = ROOT / "reports" / "clean_splits"
IMAGE_ROOT = ROOT / "data" / "raw" / "imgs" / "train"
CLASSES = [f"c{i}" for i in range(10)]
SIZE = 224


def sha256(path):
    with Path(path).open("rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest()


def read_split(split):
    if split not in ("train", "val", "test"):
        raise ValueError("Invalid split")
    audit = json.loads((CLEAN / "dataset_audit.json").read_text())
    if not audit["passed"]:
        raise ValueError("Run prepare_splits.py before training")
    df = pd.read_csv(CLEAN / f"{split}_split.csv", dtype=str)
    if len(df) != audit["splits"][split]["valid_images"]:
        raise ValueError("Manifest changed since audit")
    if df.isna().any().any() or df.duplicated(["classname", "img"]).any():
        raise ValueError("Invalid or duplicate manifest rows")
    if set(df.classname) != set(CLASSES):
        raise ValueError("Missing or unexpected classes")
    return df


def sample_train(df, per_class, seed):
    if per_class <= 0:
        return df.sample(frac=1, random_state=seed).reset_index(drop=True)
    return pd.concat([
        group.sample(n=min(per_class, len(group)), random_state=seed)
        for _, group in df.groupby("classname", sort=True)
    ]).sample(frac=1, random_state=seed).reset_index(drop=True)


def prepare_image(image):
    """RGB float32 in [0,255]; scaling to [-1,1] is inside the model."""
    return np.asarray(image.convert("RGB").resize((SIZE, SIZE), Image.Resampling.BILINEAR),
                      dtype=np.float32)


def batches(df, batch_size):
    for start in range(0, len(df), batch_size):
        rows = df.iloc[start:start + batch_size]
        images = []
        for row in rows.itertuples(index=False):
            with Image.open(IMAGE_ROOT / row.classname / row.img) as image:
                images.append(prepare_image(image))
        yield np.stack(images), np.array([CLASSES.index(c) for c in rows.classname], dtype=np.int32)
