"""V2 ten-class validation: fixed auxiliary score fusion, no test or V1 changes.

The four-group classifier provides complementary evidence, not extra ten-class labels.
This is exploratory validation; not a calibrated risk score or deployed model.
"""
import json
import time
from collections import Counter

import numpy as np
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from threadpoolctl import threadpool_limits

from dataset import CLASSES, read_split, batches, sample_train
from v2_pilot import ROOT, OUT, SEED, tf, sha256, fit
from v2_ensemble import EXPECTED_V1, CACHE, features

# c0,c5,c7,c8,c9 -> other_observed; this is NOT a safe-driving category.
GROUP = np.array([3,0,1,0,1,3,2,3,3,3], dtype=int)
WEIGHT = 0.5
PER_CLASS = 80
BUDGET = 300


def report(y, scores):
    p = scores.argmax(axis=1)
    r = classification_report(y, p, labels=list(range(10)),
                              target_names=CLASSES, zero_division=0, output_dict=True)
    return {"n":len(y),"accuracy":float(accuracy_score(y,p)),
            "f1_macro":r["macro avg"]["f1-score"],
            "c0_recall":r["c0"]["recall"],
            "c0_predicted_non_c0":int(np.sum((y==0)&(p!=0))),
            "per_class":r,
            "confusion_matrix":confusion_matrix(y,p,labels=list(range(10))).tolist()}


def fuse(p,q):
    # Multiply by auxiliary group evidence with a fixed, modest weight.
    # Preserve all original ten classes, without inferring left/right from the auxiliary.
    combined = p * np.maximum(q[:,GROUP],1e-7)**WEIGHT
    return combined / combined.sum(axis=1,keepdims=True)


def main():
    started=time.monotonic()
    OUT.mkdir(parents=True,exist_ok=True)
    path=ROOT/"models/saferoute_mvp.keras"
    if sha256(path)!=EXPECTED_V1:
        raise ValueError("Unexpected V1 model hash")
    meta=json.loads(path.with_suffix(".json").read_text())
    if meta["classes"]!=CLASSES or meta["model_sha256"]!=EXPECTED_V1:
        raise ValueError("Unexpected V1 labels or metadata")
    if not CACHE.exists():
        raise RuntimeError("Run v2_ensemble.py first to create feature cache")
    a=features(started)
    with threadpool_limits(limits=2):
        auxiliary=fit(np.concatenate([a["st"],a["dt"]]),np.concatenate([a["sty"],a["dty"]]))
    if list(auxiliary.classes_)!=list(range(4)):
        raise ValueError("Unexpected auxiliary labels")
    tf.keras.utils.set_random_seed(SEED)
    cnn=tf.keras.models.load_model(path,compile=False)
    extractor=tf.keras.applications.MobileNetV2(weights="imagenet",include_top=False,
                  input_shape=(224,224,3),pooling="avg")
    extractor.trainable=False
    df=read_split("val")
    selected=sample_train(df,PER_CLASS,SEED)
    expected={i:PER_CLASS for i in range(len(CLASSES))}
    counts=Counter(CLASSES.index(v) for v in selected.classname)
    if dict(counts)!=expected or selected.duplicated(["classname","img"]).any():
        raise ValueError(f"Expected all ten classes with {PER_CLASS} unique samples each; got {counts}")
    # Preserve the invalid first run and its selection for audit, if present.
    for name in ("fusion_val_selection.csv","fusion_comparison.json"):
        previous=OUT/name
        archived=OUT/("invalid_four_class_"+name)
        if previous.exists() and not archived.exists():
            if name.endswith(".json"):
                prior=json.loads(previous.read_text())
                if prior.get("baseline",{}).get("n")!=len(CLASSES)*PER_CLASS:
                    previous.rename(archived)
            else:
                import pandas as pd
                prior=pd.read_csv(previous)
                if len(prior)!=len(CLASSES)*PER_CLASS:
                    previous.rename(archived)
    selected.to_csv(OUT/"fusion_val_selection.csv",index=False)
    print("TEN CLASS COVERAGE:",json.dumps(dict(sorted(counts.items()))),flush=True)
    y_all,p_all,q_all=[],[],[]
    server_ms=[]
    for images,y in batches(selected,16):
        if time.monotonic()-started>BUDGET:
            raise TimeoutError("Fusion pilot time budget reached; V1 untouched")
        t=time.perf_counter()
        p=cnn(images,training=False).numpy()
        f=extractor(tf.keras.applications.mobilenet_v2.preprocess_input(images.copy()),training=False).numpy()
        with threadpool_limits(limits=2):
            q=auxiliary.predict_proba(f)
        server_ms.append((time.perf_counter()-t)*1000/len(y))
        if p.shape!=(len(y),10) or q.shape!=(len(y),4) or not np.isfinite(p).all() or not np.isfinite(q).all():
            raise ValueError("Invalid model scores")
        if (p<0).any() or (q<0).any() or not np.allclose(p.sum(axis=1),1,atol=1e-4) or not np.allclose(q.sum(axis=1),1,atol=1e-4):
            raise ValueError("Expected normalized scores")
        y_all.extend(y.tolist());p_all.append(p);q_all.append(q)
        if len(y_all)%160==0:
            print("FUSION VAL",len(y_all),"/",len(selected),flush=True)
    y=np.array(y_all)
    if dict(Counter(map(int,y)))!=expected:
        raise ValueError("Incomplete validation coverage; metrics rejected")
    p=np.concatenate(p_all);q=np.concatenate(q_all)
    combined=fuse(p,q)
    r={"model_sha256":EXPECTED_V1,"feature_cache_sha256":sha256(CACHE),
       "selection_sha256":sha256(OUT/"fusion_val_selection.csv"),
       "classes":CLASSES,"weight":WEIGHT,"test_used":False,
       "validation_counts":dict(Counter(map(int,y))),
       "baseline":report(y,p),"fusion":report(y,combined),
       "changed_predictions":int(np.sum(p.argmax(axis=1)!=combined.argmax(axis=1))),
       "batch_average_ms_per_image":float(np.mean(server_ms)),
       "seconds":round(time.monotonic()-started,2),
       "limitations":"State Farm validation reused for development; four-group labels are provisional. This is a fixed experimental score fusion, not calibrated probabilities. Batch timing is not live latency. No Drive&Act ten-class labels, no external ten-class accuracy, no test, no deployment."}
    if sha256(path)!=EXPECTED_V1:
        raise ValueError("V1 changed")
    (OUT/"fusion_comparison.json").write_text(json.dumps(r,indent=2)+"\n")
    for name in ("baseline","fusion"):
        m=r[name]
        print("TEN CLASS VALIDATION",name,json.dumps({k:m[k] for k in ("n","accuracy","f1_macro","c0_recall","c0_predicted_non_c0")}),flush=True)
    print("FUSION SUMMARY",json.dumps({k:r[k] for k in ("changed_predictions","batch_average_ms_per_image","seconds","test_used")}),flush=True)
    print("FUSION COMPLETE. V1 unchanged. No test.",flush=True)

if __name__=="__main__":
    main()
