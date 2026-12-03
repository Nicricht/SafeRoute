"""V2 pilot: compare frozen MobileNetV2 features + logistic regression with/without Drive&Act.

Only train and validation. Four auxiliary activity groups, not the original ten classes.
No camera integration, no test, no saved frames or model replacement.
Drive&Act labels are provisional until visual/temporal verification.
"""
import csv
import hashlib
import io
import json
import os
import shutil
import tempfile
import time
import zipfile
from collections import Counter, defaultdict
from pathlib import Path

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
import cv2
import numpy as np
import tensorflow as tf
from PIL import Image
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from dataset import ROOT, IMAGE_ROOT, read_split, prepare_image, sha256

DEST = ROOT / "data/external/driveandact"
OUT = ROOT / "reports/v2_pilot"
CLASSES = ["phone_interaction", "phone_call", "drinking", "other_observed"]
SF = {"c1":0,"c3":0,"c2":1,"c4":1,"c6":2,"c0":3,"c5":3,"c7":3,"c8":3,"c9":3}
DA = {"interacting_with_phone":0,"talking_on_phone":1,"drinking":2,
      "sitting_still":3,"eating":3,"reading_magazine":3,"reading_newspaper":3,
      "working_on_laptop":3,"fetching_an_object":3,"using_multimedia_display":3}
SUBJECTS = {"train":{"1","10","12","2","3","4","6","7","8","9"},
            "val":{"14","15"}}
SEED=42
CAPS={"train":100,"val":40}  # per group, per dataset, not independent events
RESERVE=8*1024**3
BUDGET=360
BATCH=16

def key(name):
    return "/".join(name.split("/")[-2:]).removesuffix(".mp4").removesuffix(".timestamps")

def check_time(start):
    if time.monotonic()-start > BUDGET:
        raise TimeoutError("V2 pilot reached 360-second budget; V1 untouched")

def balanced(rows, limit):
    """Round-robin by participant; seed fixed. Rows are (subject, label, ...)."""
    rng=np.random.default_rng(SEED)
    selected=[]
    for label in range(len(CLASSES)):
        by=defaultdict(list)
        for row in rows:
            if row[1]==label:
                by[row[0]].append(row)
        groups=[]
        for s in sorted(by):
            order=rng.permutation(len(by[s]))
            groups.append([by[s][i] for i in order])
        count=0
        while groups and count<limit:
            for g in groups:
                if count>=limit:
                    break
                if g:
                    selected.append(g.pop())
                    count+=1
            groups=[g for g in groups if g]
    return selected

def embed(base, items, labels, xs, ys):
    if not items:
        return
    arr=np.stack(items).astype(np.float32)
    features=base(tf.keras.applications.mobilenet_v2.preprocess_input(arr),training=False).numpy()
    if not np.isfinite(features).all():
        raise ValueError("Non-finite embeddings")
    xs.append(features)
    ys.extend(labels)
    items.clear()
    labels.clear()

def state_farm(base, split, start):
    df=read_split(split)
    rows=balanced([(r.subject,SF[r.classname],r.classname,r.img)
                   for r in df.itertuples(index=False)],CAPS[split])
    xs,ys,images,labels=[],[],[],[]
    for _,y,c,name in rows:
        check_time(start)
        with Image.open(IMAGE_ROOT/c/name) as image:
            images.append(prepare_image(image))
        labels.append(y)
        if len(images)==BATCH:
            embed(base,images,labels,xs,ys)
    embed(base,images,labels,xs,ys)
    print("STATE FARM",split,dict(Counter(ys)),flush=True)
    return np.concatenate(xs),np.array(ys)

def drive_act(base, split, start):
    with zipfile.ZipFile(DEST/"iccv_activities_3s.zip") as z:
        matches=[n for n in z.namelist() if n.endswith(
            f"/kinect_color/midlevel.chunks_90.split_0.{split}.csv")]
        if len(matches)!=1:
            raise ValueError("Missing RGB annotations")
        rows=[]
        seen=set()
        with z.open(matches[0]) as raw:
            for r in csv.DictReader(io.TextIOWrapper(raw,encoding="utf-8-sig")):
                s=r["participant_id"]
                if s not in SUBJECTS[split]:
                    raise ValueError("Participant split changed")
                if r["activity"] not in DA:
                    continue
                a,b=int(r["frame_start"]),int(r["frame_end"])
                if a<0 or b<=a:
                    raise ValueError("Invalid interval")
                k=key(r["file_id"])
                # At most one candidate per original annotation, not each chunk.
                ident=(k,r["annotation_id"])
                if ident in seen:
                    continue
                seen.add(ident)
                rows.append((s,DA[r["activity"]],k,(a+b)//2,r["activity"]))
    xs,ys,images,labels=[],[],[],[]
    records=[]
    with zipfile.ZipFile(DEST/"kinect_color.zip") as z:
        files={key(i.filename):i for i in z.infolist() if i.filename.endswith(".mp4")}
        times={key(n) for n in z.namelist() if n.endswith(".timestamps")}
        rows=balanced([r for r in rows if r[2] in files and r[2] in times],CAPS[split])
        groups=defaultdict(list)
        for row in rows:
            groups[row[2]].append(row)
        for k,group in sorted(groups.items()):
            check_time(start)
            info=files[k]
            if shutil.disk_usage(DEST).free-info.file_size<RESERVE:
                raise RuntimeError("Disk reserve would be exceeded")
            with tempfile.TemporaryDirectory(prefix="v2_",dir=DEST) as td:
                path=Path(td)/"sample.mp4"
                with z.open(info) as src,path.open("wb") as out:
                    shutil.copyfileobj(src,out,1024**2)
                cap=cv2.VideoCapture(str(path))
                try:
                    if not cap.isOpened():
                        raise ValueError("Video failed to open")
                    count=int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
                    for s,y,_,idx,activity in sorted(group,key=lambda r:r[3]):
                        check_time(start)
                        if not 0<=idx<count or not cap.set(cv2.CAP_PROP_POS_FRAMES,idx):
                            raise ValueError(f"Invalid seek: {k} {idx}")
                        ok,frame=cap.read()
                        actual=cap.get(cv2.CAP_PROP_POS_FRAMES)
                        if not ok or frame is None or abs(actual-(idx+1))>0.5:
                            raise ValueError(f"Invalid decoded position: {k} {idx}")
                        images.append(prepare_image(Image.fromarray(cv2.cvtColor(frame,cv2.COLOR_BGR2RGB))))
                        labels.append(y)
                        records.append({"participant":s,"video":k,"frame":idx,"annotation":activity,"group":CLASSES[y]})
                        if len(images)==BATCH:
                            embed(base,images,labels,xs,ys)
                finally:
                    cap.release()
            print("DRIVE&ACT",split,k,len(group),flush=True)
    embed(base,images,labels,xs,ys)
    if set(ys)!=set(range(len(CLASSES))):
        raise ValueError("Missing activity group")
    (OUT/f"driveact_{split}_selection.json").write_text(json.dumps(records,indent=2)+"\n")
    print("DRIVE&ACT",split,dict(Counter(ys)),flush=True)
    return np.concatenate(xs),np.array(ys)

def fit(x,y):
    # Fixed classifier configuration; scaling fit on training only.
    return make_pipeline(StandardScaler(),LogisticRegression(
        C=0.1,class_weight="balanced",max_iter=300,random_state=SEED)).fit(x,y)

def evaluate(model,x,y):
    p=model.predict(x)
    report=classification_report(y,p,labels=list(range(len(CLASSES))),
           target_names=CLASSES,output_dict=True,zero_division=0)
    return {"samples":len(y),"accuracy":float(accuracy_score(y,p)),
            "f1_macro":report["macro avg"]["f1-score"],"per_group":report,
            "confusion_matrix":confusion_matrix(y,p,labels=list(range(len(CLASSES)))).tolist()}

def main():
    start=time.monotonic()
    OUT.mkdir(parents=True,exist_ok=True)
    v1=ROOT/"models/saferoute_mvp.keras"
    original=sha256(v1)
    if original!="5ac3fd36d055e31621dbdc251bbca584b7612f968e447c7fee1af9c1572bf837":
        raise ValueError("V1 artifact changed")
    tf.keras.utils.set_random_seed(SEED)
    base=tf.keras.applications.MobileNetV2(weights="imagenet",include_top=False,
                  input_shape=(224,224,3),pooling="avg")
    base.trainable=False
    st,sty=state_farm(base,"train",start)
    sv,svy=state_farm(base,"val",start)
    dt,dty=drive_act(base,"train",start)
    dv,dvy=drive_act(base,"val",start)
    check_time(start)
    a=fit(st,sty)
    b=fit(np.concatenate([st,dt]),np.concatenate([sty,dty]))
    check_time(start)
    result={"classes":CLASSES,"seed":SEED,"v1_sha256":original,
            "train_counts":{"state_farm":dict(Counter(map(int,sty))),"driveact":dict(Counter(map(int,dty)))},
            "A_state_farm_only":{"state_farm_val":evaluate(a,sv,svy),"driveact_val":evaluate(a,dv,dvy)},
            "B_combined":{"state_farm_val":evaluate(b,sv,svy),"driveact_val":evaluate(b,dv,dvy)},
            "seconds":round(time.monotonic()-start,2),"test_used":False,
            "limitations":"Exploratory four-group validation. Drive&Act temporal/semantic alignment provisional; no equivalence to ten-class accuracy. Other observed is not safe driving. No deployment or saved classifier."}
    if sha256(v1)!=original:
        raise ValueError("V1 changed")
    (OUT/"comparison.json").write_text(json.dumps(result,indent=2)+"\n")
    print("V2 VALIDATION:",json.dumps({k:v for k,v in result.items() if k not in ("A_state_farm_only","B_combined")}),flush=True)
    for name in ("A_state_farm_only","B_combined"):
        for domain,metrics in result[name].items():
            print(name,domain,"accuracy",round(metrics["accuracy"],4),"macro_f1",round(metrics["f1_macro"],4),"n",metrics["samples"],flush=True)
    print("V2 PILOT COMPLETE. No test, no V1 changes.",flush=True)

if __name__=="__main__":
    main()
