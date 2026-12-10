"""SIC chapter 5 unit 8: compare classifiers and hard voting on the V2 pilot.

Private feature cache in reports; never uses test or modifies V1.
Run: python -u src/v2_ensemble.py
"""
import json
import time
from collections import Counter
from pathlib import Path

import numpy as np
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier, VotingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier
from threadpoolctl import threadpool_limits

from v2_pilot import (ROOT, DEST, OUT, CLASSES, SEED, tf, state_farm, drive_act,
                      evaluate, sha256)

EXPECTED_V1 = "5ac3fd36d055e31621dbdc251bbca584b7612f968e447c7fee1af9c1572bf837"
CACHE = OUT / "features.npz"
META = OUT / "features_manifest.json"
KEYS = ("st","sty","sv","svy","dt","dty","dv","dvy")


def provenance():
    paths = [ROOT/"src/v2_pilot.py", ROOT/"src/dataset.py",
             ROOT/"reports/clean_splits/train_split.csv",
             ROOT/"reports/clean_splits/val_split.csv",
             DEST/"download_manifest.json"]
    return {"source_hashes":{str(p.relative_to(ROOT)):sha256(p) for p in paths},
            "archives":{p.name:{"bytes":p.stat().st_size,"mtime_ns":p.stat().st_mtime_ns}
                        for p in (DEST/"iccv_activities_3s.zip",DEST/"kinect_color.zip")},
            "seed":SEED,"classes":CLASSES,"tensorflow":tf.__version__,
            "extractor":"MobileNetV2 ImageNet GAP 224 RGB"}


def features(start):
    prov=provenance()
    if CACHE.exists() and META.exists():
        meta=json.loads(META.read_text())
        if meta.get("provenance")==prov and meta.get("sha256")==sha256(CACHE):
            with np.load(CACHE,allow_pickle=False) as data:
                arrays={k:data[k] for k in KEYS}
            print("FEATURE CACHE VERIFIED",flush=True)
            return arrays
    tf.keras.utils.set_random_seed(SEED)
    base=tf.keras.applications.MobileNetV2(weights="imagenet",include_top=False,
                                           input_shape=(224,224,3),pooling="avg")
    base.trainable=False
    st,sty=state_farm(base,"train",start)
    sv,svy=state_farm(base,"val",start)
    dt,dty=drive_act(base,"train",start)
    dv,dvy=drive_act(base,"val",start)
    arrays=dict(zip(KEYS,(st,sty,sv,svy,dt,dty,dv,dvy)))
    tmp=OUT/"features.tmp.npz"
    np.savez_compressed(tmp,**arrays)
    tmp.replace(CACHE)
    META.write_text(json.dumps({"provenance":prov,"sha256":sha256(CACHE)},indent=2)+"\n")
    print("FEATURE CACHE SAVED",flush=True)
    return arrays


def models():
    return {
        "logistic":make_pipeline(StandardScaler(),LogisticRegression(
            C=0.1,class_weight="balanced",max_iter=300,random_state=SEED)),
        "random_forest":RandomForestClassifier(n_estimators=100,max_depth=12,
            min_samples_leaf=2,class_weight="balanced",random_state=SEED,n_jobs=1),
        "svm":make_pipeline(StandardScaler(),SVC(C=1,kernel="rbf",
            class_weight="balanced",random_state=SEED)),
        "knn":make_pipeline(StandardScaler(),KNeighborsClassifier(n_neighbors=5,
            weights="distance",n_jobs=1)),
        "decision_tree":DecisionTreeClassifier(max_depth=7,min_samples_leaf=4,
            class_weight="balanced",random_state=SEED),
        "naive_bayes":GaussianNB(),
        "boosting":GradientBoostingClassifier(n_estimators=30,max_depth=2,
            learning_rate=0.1,random_state=SEED),
    }


def main():
    start=time.monotonic()
    OUT.mkdir(parents=True,exist_ok=True)
    v1=ROOT/"models/saferoute_mvp.keras"
    if sha256(v1)!=EXPECTED_V1:
        raise ValueError("V1 hash changed")
    a=features(start)
    for x,y in (("st","sty"),("sv","svy"),("dt","dty"),("dv","dvy")):
        if a[x].ndim!=2 or a[x].shape[1]!=1280 or len(a[x])!=len(a[y]) or not np.isfinite(a[x]).all():
            raise ValueError("Invalid feature matrix")
        if set(a[y])!=set(range(4)):
            raise ValueError("Missing class")
    x=np.concatenate([a["st"],a["dt"]])
    y=np.concatenate([a["sty"],a["dty"]])
    domains={"state_farm":(a["sv"],a["svy"]),"driveact":(a["dv"],a["dvy"])}
    result={"classes":CLASSES,"v1_sha256":EXPECTED_V1,"test_used":False,
            "feature_cache_sha256":sha256(CACHE),"training_counts":dict(Counter(map(int,y))),
            "validation_counts":{k:dict(Counter(map(int,v[1]))) for k,v in domains.items()},
            "models":{},"ensemble_members":["logistic","random_forest","svm"],
            "limitations":"Four auxiliary classes, provisional labels, same reused validation; no independent test or deployment. Hard vote ties select lowest class index; report ties separately. Shared feature extractor may yield correlated errors."}
    candidates=models()
    # Fixed membership, not chosen after seeing validation.
    voting=VotingClassifier(estimators=[(n,candidates[n]) for n in result["ensemble_members"]],
                            voting="hard",n_jobs=1)
    with threadpool_limits(limits=2):
        t=time.perf_counter()
        voting.fit(x,y)
        fit_seconds=time.perf_counter()-t
        fitted={n:voting.named_estimators_[n] for n in result["ensemble_members"]}
        fitted["voting"]=voting
        print("VOTING FIT",round(fit_seconds,3),"s",flush=True)
        for name,model in candidates.items():
            if name not in fitted:
                t=time.perf_counter()
                model.fit(x,y)
                fitted[name]=model
                print("FIT",name,round(time.perf_counter()-t,3),"s",flush=True)
        for name,model in fitted.items():
            metrics={}
            for domain,(vx,vy) in domains.items():
                t=time.perf_counter()
                prediction=model.predict(vx)
                inference_ms=(time.perf_counter()-t)*1000/len(vy)
                m=evaluate(model,vx,vy)
                m["classifier_batch_ms_per_sample"]=inference_ms
                if name=="voting":
                    votes=np.stack([fitted[n].predict(vx) for n in result["ensemble_members"]],axis=1)
                    m["three_way_ties"]=int(sum(len(set(row))==3 for row in votes))
                metrics[domain]=m
                print("ENSEMBLE VALIDATION",name,domain,
                      "accuracy",round(m["accuracy"],4),"macro_f1",round(m["f1_macro"],4),
                      "n",len(vy), "ties",m.get("three_way_ties","-"),flush=True)
            result["models"][name]=metrics
    result["seconds"]=round(time.monotonic()-start,2)
    if sha256(v1)!=EXPECTED_V1:
        raise ValueError("V1 changed")
    (OUT/"ensemble_comparison.json").write_text(json.dumps(result,indent=2)+"\n")
    print("ENSEMBLE COMPLETE:",result["seconds"],"s. No test, no V1 changes.",flush=True)

if __name__=="__main__":
    main()
