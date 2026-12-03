"""Bounded fine-tuning of the selected spatial model; no test images used.

Run: timeout -k 10s 39m python -u fine_tuning.py
The spatial model and its metadata remain untouched. Promotion occurs only
after a complete validation and save/reload check. CPU budget: 36 minutes.
"""
import json
import os
import shutil
import subprocess
import time

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
import numpy as np
import tensorflow as tf
from dataset import ROOT, CLEAN, CLASSES, SIZE, read_split, sample_train, batches, sha256
from improve_model import scores

SEED = 42
BUDGET_SECONDS = 2160
PER_CLASS = 400
EPOCHS = 3
BATCH = 16
BASELINE_HASH = "cf8101936d31f39490076b5e72c189317c5b8aad46b26462e9948cc56cdec309"


def write_json(path, data):
    tmp = path.with_suffix(".tmp.json")
    tmp.write_text(json.dumps(data, indent=2) + "\n")
    tmp.replace(path)


def validate(model, rows, deadline):
    preds, labels = [], []
    n = 0
    for images, y in batches(rows, BATCH):
        if time.monotonic() >= deadline:
            return None
        pred = model(images, training=False).numpy()
        if pred.shape != (len(y), len(CLASSES)) or not np.isfinite(pred).all():
            raise ValueError("Invalid predictions")
        preds.append(pred)
        labels.append(y)
        n += len(y)
        if n % 640 == 0 or n == len(rows):
            print(f"validation: {n}/{len(rows)}", flush=True)
    return scores(np.concatenate(labels), np.concatenate(preds))


def main():
    started = time.monotonic()
    deadline = started + BUDGET_SECONDS
    tf.keras.utils.set_random_seed(SEED)
    models = ROOT / "models"
    reports = ROOT / "reports"
    if (reports / "mvp_test_metrics.json").exists():
        raise RuntimeError("Test metrics already exist. Stop: do not tune after test.")
    spatial = models / "saferoute_spatial.keras"
    selected = models / "saferoute_mvp.keras"
    candidate = models / "saferoute_finetuned_mvp.keras"
    meta = json.loads(spatial.with_suffix(".json").read_text())
    active = json.loads(selected.with_suffix(".json").read_text())
    hashes = {s: sha256(CLEAN / f"{s}_split.csv") for s in ("train", "val", "test")}
    if (sha256(spatial) != BASELINE_HASH or meta["model_sha256"] != BASELINE_HASH
            or sha256(selected) != BASELINE_HASH or active["model_sha256"] != BASELINE_HASH
            or meta["classes"] != CLASSES or meta["manifest_sha256"] != hashes):
        raise ValueError("Spatial model, active model or manifest mismatch; no changes made")
    comparison = json.loads((reports / "model_comparison.json").read_text())
    if comparison["selected_sha256"] != BASELINE_HASH or comparison["test_used"]:
        raise ValueError("Unexpected comparison evidence")
    original_scores = comparison["spatial"]
    original_key = (original_scores["f1_macro"], original_scores["accuracy"])
    best_key = original_key
    train = sample_train(read_split("train"), PER_CLASS, SEED)
    val = read_split("val")
    if set(train.subject) & set(val.subject):
        raise ValueError("Subject leakage")
    loaded = tf.keras.models.load_model(spatial, compile=False)
    extractor = loaded.get_layer("spatial_features")
    head = loaded.get_layer("spatial_head")
    base = next(layer for layer in extractor.layers if isinstance(layer, tf.keras.Model))
    extractor.trainable = True
    base.trainable = True
    for layer in base.layers:
        layer.trainable = False
    for layer in base.layers[-20:]:
        if not isinstance(layer, tf.keras.layers.BatchNormalization):
            layer.trainable = True
    head.trainable = True
    # Rebuild outer graph so training mode reaches head Dropout; keep BN in inference.
    inputs = tf.keras.Input(shape=(SIZE, SIZE, 3))
    model = tf.keras.Model(inputs, head(extractor(inputs, training=False)), name="SafeRouteFineTuned")
    model.compile(optimizer=tf.keras.optimizers.Adam(1e-5),
                  loss="sparse_categorical_crossentropy", metrics=["accuracy"])
    augmentation = tf.keras.Sequential([
        tf.keras.layers.RandomRotation(0.025, fill_mode="nearest", seed=SEED),
        tf.keras.layers.RandomTranslation(0.04, 0.04, fill_mode="nearest", seed=SEED+1),
        tf.keras.layers.RandomContrast(0.12, seed=SEED+2),
    ])
    probe, _ = next(batches(val.iloc[:1], 1))
    np.testing.assert_allclose(loaded(probe, training=False).numpy(),
                               model(probe, training=False).numpy(), rtol=1e-5, atol=1e-6)
    count = sum(int(np.prod(v.shape)) for v in base.trainable_weights)
    if not count:
        raise ValueError("No trainable backbone parameters")
    print(f"Fine-tuning: {len(train)} train, {len(val)} val, {count} trainable backbone parameters", flush=True)
    print(f"Reference: {original_scores}; test untouched; budget {BUDGET_SECONDS}s", flush=True)
    trials = []
    best_meta = None
    for epoch in range(1, EPOCHS + 1):
        if time.monotonic() >= deadline - 240:
            break
        model.reset_metrics()
        n = 0
        order = train.sample(frac=1, random_state=SEED+epoch).reset_index(drop=True)
        for images, y in batches(order, BATCH):
            if time.monotonic() >= deadline - 240:
                break
            images = augmentation(images, training=True)
            result = model.train_on_batch(images, y, return_dict=True)
            n += len(y)
            if n % 320 == 0 or n == len(train):
                print(f"epoch {epoch}: {n}/{len(train)} | elapsed {time.monotonic()-started:.1f}s | loss {float(result['loss']):.4f}", flush=True)
        if n != len(train):
            print("Time limit: incomplete epoch discarded", flush=True)
            break
        val_scores = validate(model, val, deadline - 30)
        if val_scores is None:
            print("Time limit: incomplete validation discarded", flush=True)
            break
        trials.append({"epoch": epoch, "train_accuracy": float(result["accuracy"]), "validation": val_scores})
        print(f"EPOCH {epoch} VALIDATION: {val_scores}", flush=True)
        key = (val_scores["f1_macro"], val_scores["accuracy"])
        if key > best_key:
            tmp = models / "saferoute_finetuned_mvp.tmp.keras"
            model.save(tmp)
            reloaded = tf.keras.models.load_model(tmp, compile=False)
            actual = reloaded(probe, training=False).numpy()
            np.testing.assert_allclose(actual, model(probe, training=False).numpy(), rtol=1e-5, atol=1e-6)
            if actual.shape != (1, 10) or not np.isfinite(actual).all():
                raise ValueError("Candidate reload failed")
            tmp.replace(candidate)
            best_key = key
            best_meta = {
                **meta, "model": candidate.name, "model_sha256": sha256(candidate),
                "backbone": "MobileNetV2 spatial, last 20 layers eligible except frozen BatchNormalization",
                "train_images": len(train), "train_drivers": int(train.subject.nunique()),
                "validation": val_scores, "parent_model_sha256": BASELINE_HASH,
                "config": {"seed": SEED, "per_class": PER_CLASS, "epochs_max": EPOCHS,
                           "batch_size": BATCH, "learning_rate": 1e-5,
                           "trainable_backbone_parameters": count, "selected_epoch": epoch},
                "history": trials.copy(), "tensorflow": tf.__version__,
                "git_commit": subprocess.check_output(["git","rev-parse","HEAD"], cwd=ROOT, text=True).strip(),
                "seconds": round(time.monotonic()-started, 2)
            }
            write_json(candidate.with_suffix(".json"), best_meta)
            print("Improved candidate saved and reloaded; spatial backup unchanged.", flush=True)
        # At most one non-improving epoch after an improving one; no repeated tuning.
        if len(trials) >= 2 and key < best_key:
            break
    chosen = spatial
    chosen_meta = meta
    if best_meta is not None:
        if sha256(candidate) != best_meta["model_sha256"]:
            raise ValueError("Candidate hash mismatch")
        chosen, chosen_meta = candidate, best_meta
    # Preserve source artifacts; update active files only after all checks.
    if chosen != spatial:
        if (reports / "mvp_test_metrics.json").exists():
            raise RuntimeError("Test evaluation appeared during training; no promotion")
        staging = models / "saferoute_selected.tmp.keras"
        shutil.copy2(chosen, staging)
        if sha256(staging) != chosen_meta["model_sha256"]:
            raise ValueError("Copy verification failed")
        try:
            staging.replace(selected)
            write_json(selected.with_suffix(".json"), {**chosen_meta, "model": selected.name})
        except Exception:
            shutil.copy2(spatial, selected)
            write_json(selected.with_suffix(".json"), {**meta, "model": selected.name})
            raise
    outcome = {"reference": original_scores, "trials": trials, "selected": chosen.name,
               "selected_sha256": chosen_meta["model_sha256"],
               "selection": "validation macro F1 then accuracy", "test_used": False,
               "seconds": round(time.monotonic()-started, 2), "budget_seconds": BUDGET_SECONDS,
               "spatial_backup": spatial.name}
    write_json(reports / "fine_tuning_comparison.json", outcome)
    print("FINE TUNING FINISHED:", json.dumps(outcome, indent=2), flush=True)


if __name__ == "__main__":
    main()
