"""Train a reproducible frozen-MobileNetV2 baseline; never read test images."""
import argparse
import json
import os
import subprocess
import time

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
import numpy as np
import tensorflow as tf
from dataset import ROOT, CLEAN, CLASSES, SIZE, read_split, sample_train, batches, sha256
from model import build_extractor, build_head, combine


def extract(extractor, rows, batch_size, split):
    features, labels = [], []
    start = time.monotonic()
    count = 0
    for images, y in batches(rows, batch_size):
        features.append(extractor(images, training=False).numpy())
        labels.append(y)
        count += len(y)
        if len(labels) % 10 == 0 or count == len(rows):
            print(f"{split}: {count}/{len(rows)} | {time.monotonic()-start:.1f}s", flush=True)
    return np.concatenate(features), np.concatenate(labels)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--per-class", type=int, default=400, help="0 uses all train images")
    p.add_argument("--batch-size", type=int, default=16)
    p.add_argument("--epochs", type=int, default=30)
    p.add_argument("--seed", type=int, default=42)
    args = p.parse_args()
    if args.per_class < 0 or args.batch_size < 1 or args.epochs < 1:
        p.error("Invalid training parameters")
    tf.keras.utils.set_random_seed(args.seed)
    started = time.monotonic()
    train = sample_train(read_split("train"), args.per_class, args.seed)
    val = read_split("val")
    if set(train.subject) & set(val.subject):
        raise ValueError("Driver overlap between train and validation")
    print(f"Train: {len(train)} images, {train.subject.nunique()} drivers", flush=True)
    print(f"Validation: {len(val)} images, {val.subject.nunique()} drivers", flush=True)
    print("Extracting features with frozen MobileNetV2; test untouched.", flush=True)
    extractor = build_extractor()
    x_train, y_train = extract(extractor, train, args.batch_size, "train")
    x_val, y_val = extract(extractor, val, args.batch_size, "val")
    head = build_head(x_train.shape[1], args.seed)
    history = head.fit(x_train, y_train, validation_data=(x_val, y_val),
                       epochs=args.epochs, batch_size=64, verbose=2,
                       callbacks=[tf.keras.callbacks.EarlyStopping(
                           monitor="val_loss", patience=5, restore_best_weights=True)])
    model = combine(extractor, head)
    models = ROOT / "models"
    models.mkdir(exist_ok=True)
    model_path = models / "saferoute_mvp.keras"
    temp_path = models / "saferoute_mvp.tmp.keras"
    model.save(temp_path)
    reloaded = tf.keras.models.load_model(temp_path, compile=False)
    image_batch, _ = next(batches(val.iloc[:1], 1))
    expected = model(image_batch, training=False).numpy()
    actual = reloaded(image_batch, training=False).numpy()
    np.testing.assert_allclose(expected, actual, rtol=1e-5, atol=1e-6)
    if actual.shape != (1, 10) or not np.isfinite(actual).all():
        raise ValueError("Invalid prediction shape or values")
    temp_path.replace(model_path)
    scores = head.evaluate(x_val, y_val, verbose=0, return_dict=True)
    meta = {
        "model": model_path.name, "model_sha256": sha256(model_path),
        "classes": CLASSES, "input_size": SIZE, "input_range": [0, 255],
        "preprocessing": "RGB bilinear resize; embedded Rescaling to [-1,1]",
        "backbone": "MobileNetV2 ImageNet frozen, average pooling",
        "train_images": len(train), "train_drivers": int(train.subject.nunique()),
        "train_counts": train.classname.value_counts().sort_index().to_dict(),
        "validation_images": len(val), "validation_drivers": int(val.subject.nunique()),
        "manifest_sha256": {s: sha256(CLEAN / f"{s}_split.csv") for s in ("train", "val", "test")},
        "config": vars(args), "validation": {k: float(v) for k, v in scores.items()},
        "history": {k: [float(x) for x in v] for k, v in history.history.items()},
        "seconds": round(time.monotonic()-started, 2), "tensorflow": tf.__version__,
        "git_commit": subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip()
    }
    (models / "saferoute_mvp.json").write_text(json.dumps(meta, indent=2)+"\n")
    train.to_csv(ROOT / "reports" / "train_sample.csv", index=False)
    print(f"TRAINING PASSED: {model_path}", flush=True)
    print(json.dumps({k:v for k,v in meta.items() if k != "history"}, indent=2), flush=True)


if __name__ == "__main__":
    main()
