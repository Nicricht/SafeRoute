"""Validate State Farm split manifests and images before model training.

Run from any directory: python src/validate_dataset.py
Exit code 0 = passed; 1 = data errors; 2 = execution error.
"""
import argparse
import csv
import hashlib
import json
import sys
from collections import Counter
from itertools import combinations
from pathlib import Path

from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
SPLITS = ("train", "val", "test")
CLASSES = {f"c{i}" for i in range(10)}


def audit(data_dir, manifest_dir=None):
    manifest_dir = manifest_dir or data_dir / "processed"
    image_root = data_dir / "raw" / "imgs" / "train"
    report = {"splits": {}, "overlaps": {}, "errors": []}
    subjects, paths, hashes = {}, {}, {}
    for split in SPLITS:
        manifest = manifest_dir / f"{split}_split.csv"
        stats = {"rows": 0, "valid_images": 0, "class_counts": {},
                 "subjects": 0, "missing": 0, "invalid": 0,
                 "duplicate_paths": 0, "duplicate_content": 0,
                 "examples": []}
        report["splits"][split] = stats
        subjects[split], paths[split], hashes[split] = set(), set(), set()
        counts = Counter()
        with manifest.open(encoding="utf-8-sig", newline="") as handle:
            reader = csv.DictReader(handle)
            required = {"subject", "classname", "img"}
            if not required.issubset(reader.fieldnames or []):
                raise ValueError(f"{manifest.name}: required columns {sorted(required)}")
            for row in reader:
                stats["rows"] += 1
                subject, label, name = (
                    (row.get(key) or "").strip()
                    for key in ("subject", "classname", "img")
                )
                if not subject or label not in CLASSES or not name or Path(name).name != name:
                    stats["invalid"] += 1
                    if len(stats["examples"]) < 10:
                        stats["examples"].append(f"Invalid row {stats['rows']}")
                    continue
                subjects[split].add(subject)
                counts[label] += 1
                relative = f"{label}/{name}"
                if relative in paths[split]:
                    stats["duplicate_paths"] += 1
                    continue
                paths[split].add(relative)
                path = image_root / relative
                if not path.is_file():
                    stats["missing"] += 1
                    if len(stats["examples"]) < 10:
                        stats["examples"].append(f"Missing: {relative}")
                    continue
                try:
                    digest = hashlib.sha256(path.read_bytes()).hexdigest()
                    with Image.open(path) as image:
                        image.load()
                        if image.width <= 0 or image.height <= 0:
                            raise ValueError("Empty image")
                except (OSError, ValueError, Image.DecompressionBombError):
                    stats["invalid"] += 1
                    if len(stats["examples"]) < 10:
                        stats["examples"].append(f"Unreadable: {relative}")
                    continue
                if digest in hashes[split]:
                    stats["duplicate_content"] += 1
                hashes[split].add(digest)
                stats["valid_images"] += 1
        stats["subjects"] = len(subjects[split])
        stats["class_counts"] = dict(sorted(counts.items()))
        print(f"\n{split.upper()}: {stats['rows']} rows, {stats['subjects']} drivers, "
              f"{stats['valid_images']} readable images", flush=True)
        print(f"  Classes: {stats['class_counts']}", flush=True)
        for key in ("missing", "invalid", "duplicate_paths", "duplicate_content"):
            print(f"  {key}: {stats[key]}", flush=True)
            if stats[key] and key != "duplicate_content":
                report["errors"].append(f"{split}: {key}={stats[key]}")
        for example in stats["examples"]:
            print(f"  {example}", flush=True)
        if set(counts) != CLASSES:
            report["errors"].append(f"{split}: missing classes {sorted(CLASSES - set(counts))}")
    for a, b in combinations(SPLITS, 2):
        overlap = {"subjects": sorted(subjects[a] & subjects[b]),
                   "paths": len(paths[a] & paths[b]),
                   "exact_image_hashes": len(hashes[a] & hashes[b])}
        report["overlaps"][f"{a}-{b}"] = overlap
        print(f"{a}-{b}: {overlap}", flush=True)
        if any(overlap.values()):
            report["errors"].append(f"Data leakage: {a}-{b}")
    report["passed"] = not report["errors"]
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=ROOT / "data")
    parser.add_argument("--report", type=Path, default=ROOT / "reports" / "dataset_audit.json")
    parser.add_argument("--manifest-dir", type=Path, default=None)
    args = parser.parse_args()
    try:
        report = audit(args.data_dir, args.manifest_dir)
        args.report.parent.mkdir(parents=True, exist_ok=True)
        args.report.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    except (OSError, ValueError, csv.Error) as error:
        print(f"ERROR: {error}", file=sys.stderr)
        return 2
    print(f"\nReport: {args.report}")
    print("VALIDATION PASSED" if report["passed"] else "VALIDATION FAILED")
    for error in report["errors"]:
        print(f"  - {error}")
    return 0 if report["passed"] else 1


if __name__ == "__main__":
    sys.exit(main())
