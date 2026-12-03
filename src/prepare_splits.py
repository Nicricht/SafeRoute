"""Remove identical duplicate manifest rows; never change original CSV files.

Run: python src/prepare_splits.py
The clean manifests are written to reports/clean_splits only after validation passes.
"""
import csv
import json
import sys
import tempfile
from pathlib import Path
from validate_dataset import ROOT, SPLITS, audit

FIELDS = ("subject", "classname", "img")


def main():
    source = ROOT / "data" / "processed"
    output = ROOT / "reports" / "clean_splits"
    output.parent.mkdir(parents=True, exist_ok=True)
    # Remove a previous success marker so failed re-runs cannot authorize stale splits.
    marker = output / "dataset_audit.json"
    if marker.exists():
        marker.unlink()
    seen = {}
    summary = {}
    with tempfile.TemporaryDirectory(dir=output.parent) as tmp:
        stage = Path(tmp)
        for split in SPLITS:
            name = f"{split}_split.csv"
            with (source / name).open(encoding="utf-8-sig", newline="") as f:
                reader = csv.DictReader(f)
                if set(reader.fieldnames or []) != set(FIELDS):
                    raise ValueError(f"Unexpected columns in {name}: {reader.fieldnames}")
                rows = list(reader)
            unique = []
            keys = set()
            for row in rows:
                subject, label, image = (row[k] for k in FIELDS)
                key = (label, image)
                identity = (subject, split)
                if key in seen and seen[key] != identity:
                    raise ValueError(f"Conflicting subject or split for {key}: {seen[key]} vs {identity}")
                seen[key] = identity
                exact = (subject, label, image)
                if exact not in keys:
                    keys.add(exact)
                    unique.append(row)
            with (stage / name).open("w", encoding="utf-8", newline="") as f:
                writer = csv.DictWriter(f, fieldnames=FIELDS)
                writer.writeheader()
                writer.writerows(unique)
            summary[split] = {"original_rows": len(rows), "unique_rows": len(unique),
                              "removed_exact_rows": len(rows) - len(unique)}
            print(f"{split}: {summary[split]}", flush=True)
        report = audit(ROOT / "data", stage)
        report["deduplication"] = summary
        root = ROOT / "data" / "raw" / "imgs" / "train"
        inventory = {(p.parent.name, p.name) for p in root.glob("*/*")
                     if p.is_file() and p.suffix.lower() in (".jpg", ".jpeg", ".png")}
        report["coverage"] = {"inventory_images": len(inventory),
                              "listed_unique_paths": len(seen),
                              "unlisted_images": len(inventory - set(seen))}
        print(f"Coverage: {report['coverage']}", flush=True)
        if not report["passed"]:
            print("CLEAN VALIDATION FAILED:", report["errors"], file=sys.stderr)
            return 1
        output.mkdir(parents=True, exist_ok=True)
        for split in SPLITS:
            (stage / f"{split}_split.csv").replace(output / f"{split}_split.csv")
        marker.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
        print(f"CLEAN VALIDATION PASSED: {marker}", flush=True)
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except (OSError, ValueError, csv.Error) as error:
        print(f"ERROR: {error}", file=sys.stderr)
        sys.exit(2)
