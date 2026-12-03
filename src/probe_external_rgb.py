"""Bounded Drive&Act train-only video decoding pilot; no training or frame export.

This checks file/frame access, not the semantic accuracy of annotations.
No raw images are persisted; temporary video files are deleted.
"""
import csv
import io
import json
import shutil
import tempfile
import time
import zipfile
from collections import defaultdict
from pathlib import Path

import cv2

ROOT = Path(__file__).resolve().parents[1]
DEST = ROOT / "data/external/driveandact"
GIB = 1024**3
TARGETS = ("sitting_still", "interacting_with_phone", "talking_on_phone",
           "drinking", "using_multimedia_display", "fetching_an_object",
           "looking_or_moving_around (e.g. searching)", "eating")
TRAIN = {"1","10","12","2","3","4","6","7","8","9"}
MAX_VIDEOS = 3
MAX_BYTES = 768 * 1024**2
RESERVE = 8 * GIB


def key(name):
    return "/".join(name.split("/")[-2:]).removesuffix(".mp4").removesuffix(".timestamps")


def main():
    start = time.monotonic()
    result = {"split":"split_0.train", "targets":list(TARGETS), "videos":[], "skipped":[]}
    rows = defaultdict(list)
    with zipfile.ZipFile(DEST/"iccv_activities_3s.zip") as ann:
        matches = [n for n in ann.namelist() if n.endswith(
            "/kinect_color/midlevel.chunks_90.split_0.train.csv")]
        if len(matches) != 1:
            raise ValueError("Expected one RGB training CSV")
        with ann.open(matches[0]) as raw:
            for r in csv.DictReader(io.TextIOWrapper(raw, encoding="utf-8-sig")):
                if r["participant_id"] not in TRAIN:
                    raise ValueError("Unexpected participant in training")
                if r["activity"] in TARGETS:
                    rows[key(r["file_id"])].append(r)
    with zipfile.ZipFile(DEST/"kinect_color.zip") as videos:
        files = {key(i.filename):i for i in videos.infolist() if i.filename.endswith(".mp4")}
        timestamps = {key(n) for n in videos.namelist() if n.endswith(".timestamps")}
        eligible = [(k,files[k]) for k in rows if k in files and k in timestamps
                    and files[k].file_size <= MAX_BYTES]
        # Prefer coverage of different activities and then smaller archives.
        eligible.sort(key=lambda kv:(-len({r["activity"] for r in rows[kv[0]]}),kv[1].file_size,kv[0]))
        used_subjects = set()
        for k,info in eligible:
            if len(result["videos"]) >= MAX_VIDEOS or time.monotonic()-start > 90:
                break
            subject = k.split("/")[0]
            if subject in used_subjects:
                continue
            if shutil.disk_usage(DEST).free - info.file_size < RESERVE:
                result["skipped"].append({"video":k,"reason":"disk reserve"})
                continue
            selected = {}
            for row in rows[k]:
                selected.setdefault(row["activity"],row)
            with tempfile.TemporaryDirectory(prefix="rgb_pilot_",dir=DEST) as td:
                path = Path(td)/"sample.mp4"
                with videos.open(info) as src,path.open("wb") as out:
                    shutil.copyfileobj(src,out,1024**2)
                cap = cv2.VideoCapture(str(path))
                report = {"video":k,"participant":subject,"opened":cap.isOpened(),"samples":[]}
                try:
                    count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
                    report.update(frame_count=count,fps=cap.get(cv2.CAP_PROP_FPS))
                    for label,row in selected.items():
                        a,b = int(row["frame_start"]),int(row["frame_end"])
                        mid = (a+b)//2
                        item={"activity":label,"frame_start":a,"frame_end":b,"probe_index":mid,
                              "index_in_range":0<=mid<count}
                        if cap.isOpened() and item["index_in_range"]:
                            seek=cap.set(cv2.CAP_PROP_POS_FRAMES,mid)
                            ok,frame=cap.read()
                            item.update(decoded=bool(seek and ok and frame is not None),
                                        actual_next_frame=cap.get(cv2.CAP_PROP_POS_FRAMES))
                            if ok and frame is not None:
                                item["shape"]=list(frame.shape)
                        else:
                            item["decoded"]=False
                        report["samples"].append(item)
                finally:
                    cap.release()
            result["videos"].append(report)
            used_subjects.add(subject)
            print("VIDEO PROBED:",k,flush=True)
    probes=[s for v in result["videos"] for s in v["samples"]]
    result.update(probes=len(probes),decoded=sum(bool(s["decoded"]) for s in probes),
                  seconds=round(time.monotonic()-start,2),
                  note="Frame indices treated as provisional zero-based indices. Decoding does not verify label semantics or temporal alignment.")
    out=ROOT/"reports"/"driveandact_train_probe.json"
    out.parent.mkdir(exist_ok=True)
    out.write_text(json.dumps(result,indent=2)+"\n")
    print(json.dumps(result,indent=2))
    print("PILOT COMPLETE; no training or raw frame export.")

if __name__=="__main__":
    main()
