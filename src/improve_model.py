"""Compare a stronger spatial MobileNetV2 candidate against the saved baseline.

Only train and validation images are used. Preserve baseline; choose by validation
macro F1 (accuracy tie-breaker). The held-out test is not read.
"""
import json
import os
import shutil
import subprocess
import time
from pathlib import Path

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
import numpy as np
import tensorflow as tf
from sklearn.metrics import accuracy_score, f1_score
from dataset import ROOT, CLEAN, CLASSES, SIZE, read_split, batches, sha256

SEED = 42


def scores(y, probabilities):
    pred = probabilities.argmax(axis=1)
    return {"accuracy": float(accuracy_score(y, pred)),
            "f1_macro": float(f1_score(y, pred, labels=list(range(10)),
                                       average="macro", zero_division=0))}


def collect(extractor, df, name, augment=None):
    xs, ys = [], []
    count, start = 0, time.monotonic()
    for images, y in batches(df, 16):
        if augment is not None:
            images = augment(images, training=True)
        xs.append(extractor(images, training=False).numpy())
        ys.append(y)
        count += len(y)
        if len(ys) % 20 == 0 or count == len(df):
            print(f"{name}: {count}/{len(df)} | {time.monotonic()-start:.1f}s", flush=True)
    return np.concatenate(xs), np.concatenate(ys)


def main():
    tf.keras.utils.set_random_seed(SEED)
    started = time.monotonic()
    models = ROOT / "models"
    selected = models / "saferoute_mvp.keras"
    baseline = models / "saferoute_baseline.keras"
    if not baseline.exists():
        meta = json.loads(selected.with_suffix(".json").read_text())
        if sha256(selected) != meta["model_sha256"]:
            raise ValueError("Baseline hash mismatch")
        shutil.copy2(selected, baseline)
        shutil.copy2(selected.with_suffix(".json"), baseline.with_suffix(".json"))
    baseline_meta = json.loads(baseline.with_suffix(".json").read_text())
    manifest_hashes = {s: sha256(CLEAN / f"{s}_split.csv") for s in ("train", "val", "test")}
    if sha256(baseline) != baseline_meta["model_sha256"] or manifest_hashes != baseline_meta["manifest_sha256"]:
        raise ValueError("Baseline or manifest changed")
    train = read_split("train").sample(frac=1, random_state=SEED).reset_index(drop=True)
    val = read_split("val")
    if set(train.subject) & set(val.subject):
        raise ValueError("Subject leakage")
    baseline_model = tf.keras.models.load_model(baseline, compile=False)
    probabilities, labels = [], []
    for images, y in batches(val, 16):
        probabilities.append(baseline_model(images, training=False).numpy())
        labels.append(y)
    base_scores = scores(np.concatenate(labels), np.concatenate(probabilities))
    print("BASELINE VALIDATION:", base_scores, flush=True)
    del baseline_model
    base = tf.keras.applications.MobileNetV2(input_shape=(SIZE, SIZE, 3),
        include_top=False, weights="imagenet")
    base.trainable = False
    inp = tf.keras.Input(shape=(SIZE, SIZE, 3))
    x = tf.keras.layers.Rescaling(1/127.5, offset=-1)(inp)
    x = base(x, training=False)
    # Keep coarse location of hands, phone and body; do not flip left/right.
    x = tf.keras.layers.AveragePooling2D(pool_size=4, strides=4, padding="same")(x)
    x = tf.keras.layers.Flatten()(x)
    extractor = tf.keras.Model(inp, x, name="spatial_features")
    extractor.trainable = False
    augmentation = tf.keras.Sequential([
        tf.keras.layers.RandomRotation(0.025, fill_mode="nearest", seed=SEED),
        tf.keras.layers.RandomTranslation(0.04, 0.04, fill_mode="nearest", seed=SEED+1),
        tf.keras.layers.RandomContrast(0.15, seed=SEED+2),
    ])
    print(f"Candidate: {len(train)} original train images + one augmented view each; {len(val)} validation.", flush=True)
    X, Y = collect(extractor, train, "train original")
    Xa, Ya = collect(extractor, train, "train augmented", augmentation)
    X = np.concatenate([X, Xa])
    Y = np.concatenate([Y, Ya])
    del Xa, Ya
    V, Vy = collect(extractor, val, "val")
    h_in = tf.keras.Input(shape=(X.shape[1],))
    norm = tf.keras.layers.Normalization()
    norm.adapt(X)
    h = norm(h_in)
    h = tf.keras.layers.Dropout(0.5, seed=SEED)(h)
    h = tf.keras.layers.Dense(64, activation="relu", kernel_regularizer=tf.keras.regularizers.l2(0.001))(h)
    h = tf.keras.layers.Dropout(0.35, seed=SEED+1)(h)
    out = tf.keras.layers.Dense(10, activation="softmax")(h)
    head = tf.keras.Model(h_in, out, name="spatial_head")
    head.compile(optimizer=tf.keras.optimizers.Adam(0.0003),
                 loss="sparse_categorical_crossentropy", metrics=["accuracy"])
    history = head.fit(X, Y, validation_data=(V, Vy), epochs=35, batch_size=128, verbose=2,
        callbacks=[tf.keras.callbacks.EarlyStopping(monitor="val_loss", patience=6, restore_best_weights=True)])
    cand_scores = scores(Vy, head.predict(V, batch_size=128, verbose=0))
    cand_scores["loss"] = float(head.evaluate(V, Vy, verbose=0, return_dict=True)["loss"])
    model = tf.keras.Model(inp, head(extractor(inp, training=False), training=False), name="SafeRouteSpatial")
    candidate = models / "saferoute_spatial.keras"
    tmp = models / "saferoute_spatial.tmp.keras"
    model.save(tmp)
    check = tf.keras.models.load_model(tmp, compile=False)
    image, _ = next(batches(val.iloc[:1], 1))
    actual = check(image, training=False).numpy()
    np.testing.assert_allclose(actual, model(image, training=False).numpy(), rtol=1e-5, atol=1e-6)
    if actual.shape != (1, 10) or not np.isfinite(actual).all():
        raise ValueError("Invalid model output")
    tmp.replace(candidate)
    meta = {"model": candidate.name, "model_sha256": sha256(candidate), "classes": CLASSES,
            "input_size": SIZE, "input_range": [0,255],
            "preprocessing": "RGB bilinear resize; embedded Rescaling to [-1,1]",
            "backbone": "MobileNetV2 ImageNet frozen; 2x2 spatial average pooling",
            "train_images": len(train), "train_drivers": int(train.subject.nunique()),
            "validation_images": len(val), "validation_drivers": int(val.subject.nunique()),
            "manifest_sha256": manifest_hashes, "validation": cand_scores,
            "config": {"seed": SEED, "epochs": 35, "batch_size": 128, "augmented_views": 1},
            "history": {k: [float(v) for v in vs] for k, vs in history.history.items()},
            "seconds": round(time.monotonic()-started, 2), "tensorflow": tf.__version__,
            "git_commit": subprocess.check_output(["git","rev-parse","HEAD"], cwd=ROOT, text=True).strip()}
    candidate.with_suffix(".json").write_text(json.dumps(meta, indent=2)+"\n")
    winner = candidate if (cand_scores["f1_macro"], cand_scores["accuracy"]) > (base_scores["f1_macro"], base_scores["accuracy"]) else baseline
    winner_meta = json.loads(winner.with_suffix(".json").read_text())
    winner_meta["model"] = selected.name
    shutil.copy2(winner, selected)
    selected.with_suffix(".json").write_text(json.dumps(winner_meta, indent=2)+"\n")
    comparison = {"baseline": base_scores, "spatial": cand_scores, "selected": winner.name,
                  "selected_sha256": winner_meta["model_sha256"],
                  "selection": "validation macro F1 then accuracy", "test_used": False,
                  "seconds": round(time.monotonic()-started, 2)}
    (ROOT / "reports" / "model_comparison.json").write_text(json.dumps(comparison, indent=2)+"\n")
    print("COMPARISON PASSED:", json.dumps(comparison, indent=2), flush=True)


if __name__ == "__main__":
    main()
