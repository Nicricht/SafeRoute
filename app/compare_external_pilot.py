"""Compare the existing CNN against the 24 train-only Drive&Act pilot frames.

No new model, no test-set selection, no published or saved photos.
Optional --review-local opens a localhost-only visual review in AWS.
"""
import argparse
import json
import shutil
import tempfile
import zipfile
from collections import Counter
from pathlib import Path

import cv2
from app import ROOT, EXPECTED_HASH, load_verified_model, classify, gr

DEST = ROOT / "data/external/driveandact"
TRAIN = {"vp1","vp10","vp12","vp2","vp3","vp4","vp6","vp7","vp8","vp9"}
# Only these two activity labels are reasonably close to State Farm.
COMPATIBLE = {"talking_on_phone":{"c2","c4"},"drinking":{"c6"}}
RESERVE = 8 * 1024**3


def key(name):
    return "/".join(name.split("/")[-2:]).removesuffix(".mp4")


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--review-local",action="store_true")
    args=p.parse_args()
    pilot=json.loads((ROOT/"reports/driveandact_train_probe.json").read_text())
    if pilot["split"] != "split_0.train" or not 0 < pilot["probes"] <= 24:
        raise ValueError("Expected bounded training pilot")
    model=load_verified_model()
    records=[]
    gallery=[]
    with zipfile.ZipFile(DEST/"kinect_color.zip") as z:
        files={key(i.filename):i for i in z.infolist() if i.filename.endswith(".mp4")}
        for video in pilot["videos"]:
            k=video["video"]
            if k.split("/")[0] not in TRAIN or k not in files:
                raise ValueError("Not a training pilot video")
            info=files[k]
            if shutil.disk_usage(DEST).free - info.file_size < RESERVE:
                raise RuntimeError("Disk reserve would be exceeded")
            with tempfile.TemporaryDirectory(prefix="rgb_compare_",dir=DEST) as td:
                path=Path(td)/"video.mp4"
                with z.open(info) as src,path.open("wb") as out:
                    shutil.copyfileobj(src,out,1024**2)
                cap=cv2.VideoCapture(str(path))
                try:
                    for sample in video["samples"]:
                        if not sample["decoded"]:
                            continue
                        idx=int(sample["probe_index"])
                        if not cap.set(cv2.CAP_PROP_POS_FRAMES,idx):
                            raise RuntimeError("Could not seek to pilot frame")
                        ok,bgr=cap.read()
                        if not ok or bgr is None:
                            raise RuntimeError("Could not decode pilot frame")
                        rgb=cv2.cvtColor(bgr,cv2.COLOR_BGR2RGB)
                        _,scores,_=classify(model,rgb)
                        name,score=max(scores.items(),key=lambda item:item[1])
                        label=sample["activity"]
                        predicted=name.split(" ",1)[0]
                        compatibility=(predicted in COMPATIBLE[label] if label in COMPATIBLE else None)
                        record={"participant":k.split("/")[0],"video":k,"frame":idx,
                                "annotation":label,"prediction":name,"score":score,
                                "provisional_label_agreement":compatibility}
                        records.append(record)
                        if args.review_local:
                            gallery.append((rgb,f"{label} | {name} ({score:.1%})"))
                        print(f"{record['participant']} | {label:45s} | {name} | {score:.1%}",flush=True)
                finally:
                    cap.release()
    compared=[r for r in records if r["provisional_label_agreement"] is not None]
    result={"model_sha256":EXPECTED_HASH,"partition":"Drive&Act split_0.train only",
            "samples":len(records),"prediction_counts":dict(Counter(r["prediction"] for r in records)),
            "strictly_comparable_samples":len(compared),
            "provisional_agreements":sum(r["provisional_label_agreement"] for r in compared),
            "records":records,"limitations":"Exploratory sample; semantic and temporal alignment not visually verified. No accuracy or generalization estimate. Other labels have no strict equivalence."}
    out=ROOT/"reports"/"driveandact_pilot_predictions.json"
    out.write_text(json.dumps(result,indent=2,ensure_ascii=False)+"\n")
    print("PILOT SUMMARY:",json.dumps({k:v for k,v in result.items() if k!="records"},ensure_ascii=False))
    if args.review_local:
        with gr.Blocks(title="SafeRoute | Revisión privada") as demo:
            gr.Markdown("# Revisión de fotogramas de entrenamiento\n"
                        "Contrasta las anotaciones con el fotograma. No es una evaluación independiente.")
            gr.Gallery(value=gallery,columns=3,label="Anotación | predicción CNN",interactive=False)
        demo.launch(server_name="127.0.0.1",share=False)
    print("COMPARISON COMPLETE: model unchanged, no exported frames.")

if __name__=="__main__":
    main()
