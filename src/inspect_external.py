"""Inspect downloaded Drive&Act archives without extracting or training."""
import collections
import csv
import io
import json
import shutil
import zipfile
from pathlib import Path, PurePosixPath

ROOT = Path(__file__).resolve().parents[1]
DEST = ROOT / "data" / "external" / "driveandact"

def main():
    manifest = json.loads((DEST/"download_manifest.json").read_text())
    result = {"free_bytes":shutil.disk_usage(DEST).free,"archives":[]}
    for item in manifest:
        if item.get("status") not in ("downloaded","present"):
            continue
        path = DEST / item["file"]
        with zipfile.ZipFile(path) as z:
            files = [i for i in z.infolist() if not i.is_dir()]
            extensions = collections.Counter(PurePosixPath(i.filename).suffix.lower() for i in files)
            summary = {"archive":path.name,"files":len(files),"extensions":dict(extensions),
                       "paths_sample":[i.filename for i in files[:12]],"table_samples":[]}
            if "activities" in path.name:
                candidates = [i for i in files if PurePosixPath(i.filename).suffix.lower() in (".csv",".tsv",".txt",".json")]
                for i in candidates[:6]:
                    with z.open(i) as stream:
                        sample = stream.read(8192).decode("utf-8-sig",errors="replace")
                    summary["table_samples"].append({"path":i.filename,"first_lines":sample.splitlines()[:5]})
            result["archives"].append(summary)
    out = ROOT/"reports"/"driveandact_inventory.json"
    out.parent.mkdir(exist_ok=True)
    out.write_text(json.dumps(result,indent=2,ensure_ascii=False)+"\n")
    print(json.dumps(result,indent=2,ensure_ascii=False))
    print("INVENTORY COMPLETE: no extraction or training performed.")

if __name__ == "__main__":
    main()
