"""Download official Drive&Act assets into an isolated, size-bounded directory.

Research only. No training. No changes to original dataset.
Usage: python src/download_external.py
Optional: python src/download_external.py --rgb
"""
import argparse
import hashlib
import json
import shutil
import time
import urllib.request
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DEST = ROOT / "data" / "external" / "driveandact"
GiB = 1024**3
RESERVE = 8 * GiB
FILES = {
    "activities": ("iccv_activities_3s.zip", 256 * 1024**2),
    "pose": ("iccv_openpose_3d.zip", 2 * GiB),
    "rgb": ("kinect_color.zip", 5 * GiB),
}
BASE = "https://www.driveandact.com/dataset/"


def download(kind):
    name, limit = FILES[kind]
    dest = DEST / name
    tmp = dest.with_suffix(".part")
    url = BASE + name
    if dest.exists() and zipfile.is_zipfile(dest):
        print("ALREADY PRESENT:", name, flush=True)
        return {"file": name, "bytes": dest.stat().st_size, "status": "present"}
    max_bytes = min(limit, shutil.disk_usage(DEST).free - RESERVE)
    if max_bytes <= 0:
        raise RuntimeError("Insufficient free space: preserve 8 GiB")
    digest = hashlib.sha256()
    total = 0
    started = time.monotonic()
    try:
        request = urllib.request.Request(url, headers={"User-Agent": "SafeRoute academic research"})
        with urllib.request.urlopen(request, timeout=30) as response:
            if not response.geturl().startswith("https://"):
                raise ValueError("Unexpected non-HTTPS redirect")
            length = response.headers.get("Content-Length")
            if length and int(length) > max_bytes:
                raise ValueError(f"Remote file {int(length)} exceeds allowed {max_bytes} bytes")
            with tmp.open("wb") as out:
                while True:
                    block = response.read(1024**2)
                    if not block:
                        break
                    total += len(block)
                    if total > max_bytes or time.monotonic()-started > 300:
                        raise ValueError("Download size/time budget reached")
                    digest.update(block)
                    out.write(block)
            if length and total != int(length):
                raise ValueError("Incomplete download")
        if not zipfile.is_zipfile(tmp):
            raise ValueError("Response is not a ZIP archive")
        with zipfile.ZipFile(tmp) as z:
            entries = len(z.infolist())
            expanded = sum(i.file_size for i in z.infolist())
        tmp.replace(dest)
        print("DOWNLOADED:", name, total, "bytes;", entries, "entries", flush=True)
        return {"file":name,"url":url,"bytes":total,"sha256":digest.hexdigest(),
                "entries":entries,"uncompressed_bytes":expanded,"status":"downloaded"}
    finally:
        if tmp.exists():
            tmp.unlink()


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--rgb",action="store_true",help="Also attempt RGB archive within 5 GiB/5 min cap")
    args = p.parse_args()
    DEST.mkdir(parents=True,exist_ok=True)
    results = []
    for kind in ["activities","pose"] + (["rgb"] if args.rgb else []):
        try:
            results.append(download(kind))
        except Exception as error:
            print("SKIPPED:", kind, str(error), flush=True)
            results.append({"kind":kind,"status":"blocked","reason":str(error)})
    (DEST/"download_manifest.json").write_text(json.dumps(results,indent=2)+"\n")
    print(json.dumps(results,indent=2),flush=True)
    print("Original dataset and models untouched.",flush=True)


if __name__ == "__main__":
    main()
