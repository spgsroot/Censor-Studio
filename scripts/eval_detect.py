#!/usr/bin/env python3
"""Evaluate censor.exe detection against a ground-truth manifest.

Manifest format: JSON list of {"path": ..., "regions": [{"kind": ..., "bbox": {x,y,width,height}}]}.
An empty regions list marks a clean page. A prediction matches when kind is equal
and IoU >= 0.5. The detector runs on copies in a temporary directory so source
tree sidecars are never modified.

Paths without a prefix are resolved relative to the project root (absolute paths
are also accepted). Paths prefixed with "dataset:" are resolved under
--dataset-dir or the TOKAI_DATASET environment variable.
"""
import argparse, json, os, shutil, subprocess, sys, tempfile
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent

def iou(a, b):
    ax1, ay1, ax2, ay2 = a["x"], a["y"], a["x"] + a["width"], a["y"] + a["height"]
    bx1, by1, bx2, by2 = b["x"], b["y"], b["x"] + b["width"], b["y"] + b["height"]
    ix = max(0, min(ax2, bx2) - max(ax1, bx1))
    iy = max(0, min(ay2, by2) - max(ay1, by1))
    inter = ix * iy
    union = a["width"] * a["height"] + b["width"] * b["height"] - inter
    return inter / union if union else 0.0

def resolve_source(entry_path, dataset_dir):
    if entry_path.startswith("dataset:"):
        if not dataset_dir:
            raise SystemExit(
                "manifest uses dataset: paths; pass --dataset-dir or set TOKAI_DATASET"
            )
        return Path(dataset_dir) / entry_path[len("dataset:"):]
    path = Path(entry_path)
    return path if path.is_absolute() else PROJECT_ROOT / path

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--binary", default="target/release/censor.exe")
    ap.add_argument("--manifest", default="docs/workflows/tokai_gt.json")
    ap.add_argument(
        "--dataset-dir",
        default=os.environ.get("TOKAI_DATASET"),
        help="dataset root for manifest entries prefixed with dataset: (default: $TOKAI_DATASET)",
    )
    ap.add_argument("--model", action="store_true", help="also run the Torch model")
    args = ap.parse_args()
    manifest_path = Path(args.manifest)
    if not manifest_path.is_absolute() and not manifest_path.exists():
        manifest_path = PROJECT_ROOT / manifest_path
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    tmp = Path(tempfile.mkdtemp(prefix="censor_eval_"))
    copied = []
    try:
        for i, entry in enumerate(manifest):
            src = resolve_source(entry["path"], args.dataset_dir)
            if not src.is_file():
                raise SystemExit(
                    f"missing manifest source: {src} "
                    "(use --dataset-dir or TOKAI_DATASET for dataset: paths)"
                )
            dst = tmp / f"{i:02d}_{src.name}"
            shutil.copy2(src, dst)
            copied.append((entry, src, dst))
        cmd = [args.binary, "detect", str(tmp), "--json"]
        cmd.append("--use-model" if args.model else "--no-model")
        out = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", check=True)
        report = {}
        for item in json.loads(out.stdout)["detected"]:
            name = Path(item["path"]).name
            if args.model and any("heuristics only" in w for w in item.get("warnings", [])):
                raise SystemExit(f"{name}: model fallback: {item['warnings']}")
            report[name] = item["regions"]
        totals = {}
        def bucket(kind):
            return totals.setdefault(kind, {"tp": 0, "fp": 0, "fn": 0})
        ok = True
        for entry, src, dst in copied:
            if dst.name not in report:
                raise SystemExit(f"{src.name}: missing detector result")
            preds = list(report[dst.name])
            expected = list(entry["regions"])
            used = [False] * len(preds)
            tp = fp = fn = 0
            for exp in expected:
                match = None
                for j, pred in enumerate(preds):
                    if not used[j] and pred["kind"] == exp["kind"] and iou(pred["bbox"], exp["bbox"]) >= 0.5:
                        match = j
                        break
                if match is None:
                    fn += 1
                    ok = False
                    bucket(exp["kind"])["fn"] += 1
                else:
                    used[match] = True
                    tp += 1
                    bucket(exp["kind"])["tp"] += 1
            for j, pred in enumerate(preds):
                if not used[j]:
                    fp += 1
                    ok = False
                    bucket(pred["kind"])["fp"] += 1
            print(f"{src.name:24} expected={len(expected):2} tp={tp:2} fp={fp:2} fn={fn:2}")
            if fp or fn:
                print("   preds:", [(p["kind"], p["bbox"]) for p in preds])
        print("TOTAL", totals)
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
    sys.exit(0 if ok else 1)

if __name__ == "__main__":
    main()
