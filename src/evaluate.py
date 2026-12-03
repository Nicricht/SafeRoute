"""Evaluate the selected MVP model on untouched, deduplicated test drivers."""
import json
import os
import time

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
import numpy as np
import tensorflow as tf
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from dataset import ROOT, CLEAN, CLASSES, read_split, batches, sha256

def main():
    path = ROOT / "models" / "saferoute_mvp.keras"
    meta = json.loads(path.with_suffix(".json").read_text())
    if sha256(path) != meta["model_sha256"] or meta["classes"] != CLASSES:
        raise ValueError("Model or classes do not match metadata")
    for split, digest in meta["manifest_sha256"].items():
        if sha256(CLEAN / f"{split}_split.csv") != digest:
            raise ValueError(f"Manifest changed: {split}")
    test = read_split("test")
    train = read_split("train")
    val = read_split("val")
    if set(test.subject) & (set(train.subject) | set(val.subject)):
        raise ValueError("Test subject leakage")
    model = tf.keras.models.load_model(path, compile=False)
    truth, pred = [], []
    started = time.monotonic()
    for images, y in batches(test, 16):
        probabilities = model(images, training=False).numpy()
        if probabilities.shape != (len(y), 10) or not np.isfinite(probabilities).all():
            raise ValueError("Invalid prediction")
        truth.extend(y.tolist())
        pred.extend(probabilities.argmax(axis=1).tolist())
        if len(truth) % 160 == 0 or len(truth) == len(test):
            print(f"test: {len(truth)}/{len(test)}", flush=True)
    labels = list(range(10))
    report = classification_report(truth, pred, labels=labels, target_names=CLASSES,
                                   output_dict=True, zero_division=0)
    binary = classification_report(np.array(truth) != 0, np.array(pred) != 0,
                                   labels=[False, True], target_names=["normal", "distraction"],
                                   output_dict=True, zero_division=0)
    cm = confusion_matrix(truth, pred, labels=labels)
    result = {"model_sha256": meta["model_sha256"], "test_images": len(test),
              "test_drivers": int(test.subject.nunique()),
              "accuracy": float(accuracy_score(truth, pred)),
              "precision_macro": report["macro avg"]["precision"],
              "recall_macro": report["macro avg"]["recall"],
              "f1_macro": report["macro avg"]["f1-score"],
              "per_class": report, "binary": binary,
              "confusion_matrix": cm.tolist(), "seconds": round(time.monotonic()-started, 2)}
    out = ROOT / "reports"
    out.mkdir(exist_ok=True)
    (out / "mvp_test_metrics.json").write_text(json.dumps(result, indent=2)+"\n")
    print(classification_report(truth, pred, labels=labels, target_names=CLASSES, digits=4,
                                zero_division=0), flush=True)
    print("TEST METRICS:", json.dumps({k:v for k,v in result.items() if k not in ("per_class","binary","confusion_matrix")}), flush=True)
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(9, 8))
    im = ax.imshow(cm, cmap="Blues")
    fig.colorbar(im, ax=ax)
    ax.set(xticks=labels, yticks=labels, xticklabels=CLASSES, yticklabels=CLASSES,
           xlabel="Predicción", ylabel="Etiqueta real", title="SafeRoute: matriz de confusión (test)")
    for i in labels:
        for j in labels:
            ax.text(j, i, str(cm[i,j]), ha="center", va="center",
                    color="white" if cm[i,j] > cm.max()/2 else "black")
    fig.tight_layout()
    fig.savefig(out / "mvp_confusion_matrix.png", dpi=180)
    print("EVALUATION PASSED", flush=True)

if __name__ == "__main__":
    main()
