"""Audit one official Drive&Act RGB split and label coverage without extracting videos."""
import csv
import io
import json
import re
import zipfile
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DEST = ROOT / "data" / "external" / "driveandact"


def video_key(name):
    return "/".join(name.split("/")[-2:]).removesuffix(".mp4").removesuffix(".timestamps")


def main():
    with zipfile.ZipFile(DEST/"kinect_color.zip") as z:
        videos = Counter(video_key(n) for n in z.namelist() if n.endswith(".mp4"))
        timestamps = Counter(video_key(n) for n in z.namelist() if n.endswith(".timestamps"))
    result = {"video_files":sum(videos.values()),"unique_video_keys":len(videos),
              "duplicate_video_keys":[k for k,v in videos.items() if v>1],
              "videos_without_timestamps":sorted(set(videos)-set(timestamps)),
              "timestamps_without_video":sorted(set(timestamps)-set(videos)),
              "splits":{}}
    with zipfile.ZipFile(DEST/"iccv_activities_3s.zip") as z:
        for level in ("tasklevel","midlevel","objectlevel"):
            groups = {}
            subjects = {}
            for split in ("train","val","test"):
                pattern = rf"(?:^|/)kinect_color/{level}\.chunks_90\.split_0\.{split}\.csv$"
                matches = [n for n in z.namelist() if re.search(pattern,n)]
                if len(matches)!=1:
                    groups[split]={"error":"Expected exactly one RGB annotation CSV","matches":matches}
                    continue
                counts, objects, missing, ids = Counter(),Counter(),Counter(),set()
                matched = rows = invalid = 0
                with z.open(matches[0]) as raw:
                    for row in csv.DictReader(io.TextIOWrapper(raw,encoding="utf-8-sig")):
                        rows += 1
                        ids.add(row["participant_id"])
                        counts[row["activity"]] += 1
                        if row.get("object"):
                            objects[row["object"]] += 1
                        key = video_key(row["file_id"])
                        if key in videos:
                            matched += 1
                        else:
                            missing[key] += 1
                        try:
                            a,b = int(row["frame_start"]),int(row["frame_end"])
                            invalid += int(a < 0 or b <= a)
                        except (ValueError,TypeError):
                            invalid += 1
                subjects[split]=ids
                groups[split]={"rows":rows,"participants":sorted(ids),"matched_rows":matched,
                               "invalid_intervals":invalid,"unmatched_video_keys":dict(missing),
                               "activities":dict(counts.most_common()),"objects":dict(objects.most_common())}
            result["splits"][level]={"partitions":groups,
                "participant_overlap":{f"{a}/{b}":sorted(subjects[a]&subjects[b])
                    for a,b in (("train","val"),("train","test"),("val","test"))
                    if a in subjects and b in subjects}}
    out=ROOT/"reports"/"driveandact_rgb_audit.json"
    out.parent.mkdir(exist_ok=True)
    out.write_text(json.dumps(result,indent=2)+"\n")
    print(json.dumps(result,indent=2))
    print("RGB AUDIT COMPLETE: no frame extraction or training.")

if __name__=="__main__":
    main()
