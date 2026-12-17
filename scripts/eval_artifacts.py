#!/usr/bin/env python3
"""Rank paired repairs without fitting thresholds or weights. Higher scores are worse."""

import argparse
import gc
import json
import subprocess
import sys
import tempfile
from importlib.util import find_spec
from pathlib import Path
from io import BytesIO
from time import perf_counter

from PIL import Image, ImageDraw

DETECTORS = ("math", "pal", "vst", "hadm-l", "hadm-g")
CATEGORIES = (
    "rectangular seam",
    "tone step",
    "contour shift",
    "pattern discontinuity",
    "outside leak",
    "residual bar",
)
LABELS = ("clean", "defective")


def illustration(style, offset):
    paper, ink, accent = [
        ("#fff3dc", "#293349", "#e87950"),
        ("#daeded", "#173f46", "#56ad97"),
        ("#ededed", "#222222", "#999999"),
    ][style]
    image = Image.new("RGB", (512, 512), paper)
    draw = ImageDraw.Draw(image)
    draw.ellipse(
        (54 + offset, 54, 458 + offset, 458), fill=accent, outline=ink, width=7
    )
    for i in range(-512, 1024, 24):
        if style == 0:
            draw.line((i, 0, i + 512, 512), ink, 3)
        elif style == 1:
            for j in range(0, 512, 24):
                draw.ellipse((i, j, i + 8, j + 8), fill=ink)
        else:
            draw.line((0, i, 512, i), ink, 4)
    points = [(0, 390), (155, 210 + offset), (295, 280), (512, 95)]
    draw.line(points, paper, 36)
    draw.line(points, ink, 12)
    return image


def make_pair(scene, category, clean, box):
    x, y, r, b = box
    mask = Image.new("L", clean.size)
    mask.paste(255, box)
    original = clean.copy()
    original.paste("black", box)
    bad = clean.copy()
    if category == "rectangular seam":
        ImageDraw.Draw(bad).rectangle(
            (x + 5, y + 5, r - 6, b - 6), outline="white", width=5
        )
    elif category == "tone step":
        half = ((x + r) // 2, y, r, b)
        bad.paste(clean.crop(half).point(lambda v: v * 0.45), half)
    elif category in ("contour shift", "pattern discontinuity", "face shift"):
        dx, dy = {
            "contour shift": (0, 35),
            "pattern discontinuity": (12, -6),
            "face shift": (17, 7),
        }[category]
        bad.paste(clean.crop((x + dx, y + dy, r + dx, b + dy)), box)
    elif category == "outside leak":
        bad.paste("#ea3865", (r, y, r + 32, b))
    elif category == "residual bar":
        bad.paste("black", (x + 4, b - 19, r - 4, b - 3))
    else:
        raise ValueError(category)
    return {
        "id": scene + "_" + category.replace(" ", "_"),
        "category": category,
        "original": original,
        "mask": mask,
        "clean": clean,
        "defective": bad,
    }


def fixtures(skipped):
    for style in range(3):
        for i, category in enumerate(CATEGORIES):
            x, y = 144 + 17 * style, 184 + 6 * i
            yield make_pair(
                f"geometry{style}",
                category,
                illustration(style, 8 * i - 20),
                (x, y, x + 174, y + 104),
            )

    # Read bundled samples directly: no downloads or user image directories.
    spec = find_spec("skimage")
    for scene, cases in [
        (
            "astronaut",
            [
                ("face shift", (187, 89, 260, 121)),
                ("residual bar", (95, 308, 245, 389)),
            ],
        ),
        (
            "coffee",
            [
                ("contour shift", (144, 94, 302, 196)),
                ("tone step", (231, 210, 389, 302)),
            ],
        ),
    ]:
        path = (
            Path(spec.origin).parent / "data" / (scene + ".png")
            if spec and spec.origin
            else None
        )
        if not path or not path.is_file():
            skipped.append(f"{scene}: bundled skimage sample unavailable")
            continue
        with Image.open(path) as image:
            clean = image.convert("RGB")
        for category, box in cases:
            yield make_pair(scene, category, clean, box)


def holdout():
    """Independent images and small perturbations, fixed before running this split."""
    spec = find_spec("skimage")
    if not spec or not spec.origin:
        raise SystemExit("Holdout requires bundled scikit-image samples")
    root = Path(spec.origin).parent / "data"

    def compressed(image):
        buf = BytesIO()
        image.save(buf, "JPEG", quality=90)
        return Image.open(buf).convert("RGB")

    for i, filename in enumerate(
        (
            "camera.png",
            "coins.png",
            "brick.png",
            "chelsea.png",
            "motorcycle_left.png",
            "rocket.jpg",
            "grass.png",
            "page.png",
        )
    ):
        with Image.open(root / filename) as im:
            base = im.convert("RGB").resize((448, 384), Image.Resampling.LANCZOS)
        for k, category in enumerate(("small shift", "tone mismatch", "thin seam")):
            x, y = 93 + (i * 37 + k * 47) % 150, 88 + (i * 13 + k * 53) % 140
            box = (x, y, x + 96, y + 64)
            mask = Image.new("L", base.size)
            mask.paste(255, box)
            source = base.copy()
            source.paste("black", (x + 7, y + 16, x + 89, y + 48))
            bad = base.copy()
            if k == 0:
                bad.paste(base.crop((x + 5, y + 3, x + 101, y + 67)), box)
            else:
                patch = box if k == 1 else (x + 8, y + 13, x + 88, y + 15)
                bad.paste(
                    base.crop(patch).point(lambda v: v + 24 if k == 1 else v * 0.55),
                    patch,
                )
            yield dict(
                id=f"holdout{i}_{k}",
                category=category,
                original=compressed(source),
                mask=mask,
                clean=compressed(base),
                defective=compressed(bad),
            )


def summarize(rows):
    pairs = [
        (row["clean"]["score"], row["defective"]["score"])
        for row in rows
        if all("score" in row[label] for label in LABELS)
    ]
    n = len(pairs)
    wins = sum(d > c for c, d in pairs)
    ties = sum(d == c for c, d in pairs)
    # ROC AUC compares every positive against every negative, not just its mate.
    credit = sum((d > c) + 0.5 * (d == c) for _, d in pairs for c, _ in pairs)
    return {
        "complete_pairs": n,
        "incomplete_pairs": len(rows) - n,
        "win_rate": wins / n if n else None,
        "tie_rate": ties / n if n else None,
        "loss_rate": (n - wins - ties) / n if n else None,
        "roc_auc": credit / (n * n) if n else None,
    }


def inspect_math(binary, folder, label):
    proc = subprocess.run(
        [
            binary,
            "inspect",
            folder / "original.png",
            folder / f"{label}.png",
            "--mask",
            folder / "mask.png",
        ],
        capture_output=True,
        timeout=120,
    )
    if proc.returncode:
        raise RuntimeError(
            f"exit {proc.returncode}: {proc.stderr.decode(errors='replace').strip()}"
        )
    return json.loads(proc.stdout)["math"]


def evaluate(args, name, pairs, root):
    rows = []
    report = {"examples": rows, "ok": True}
    start = perf_counter()
    detector = None
    try:
        if name != "math":
            import artifact_models

            detector = artifact_models.load_detector(name, args.model_dir, args.device)
        ready = perf_counter()
        report["startup_s"] = ready - start if name != "math" else None
        for pair in pairs:
            row = {"id": pair["id"], "category": pair["category"]}
            rows.append(row)
            for label in LABELS:
                sample = row[label] = {}
                before = perf_counter()
                try:
                    if name == "math":
                        result = inspect_math(args.binary, root / pair["id"], label)
                    else:
                        result = artifact_models.inspect(
                            detector,
                            name,
                            pair["original"].copy(),
                            pair[label].copy(),
                            pair["mask"].copy(),
                        )
                    score = float(result["score"])
                    if not 0 <= score <= 1:
                        raise ValueError(f"invalid score: {score}")
                    sample["score"] = score
                except Exception as exc:
                    sample["error"] = f"{type(exc).__name__}: {exc}"
                    report["ok"] = False
                sample["seconds"] = perf_counter() - before
        end = perf_counter()
        report["including_startup_s"] = end - start
        report["excluding_startup_s"] = end - ready if name != "math" else None
        report["summary"] = summarize(rows)
        report["by_category"] = {
            cat: summarize([r for r in rows if r["category"] == cat])
            for cat in sorted({r["category"] for r in rows})
        }
    except Exception as exc:
        report.update(
            ok=False,
            error=f"{type(exc).__name__}: {exc}",
            including_startup_s=perf_counter() - start,
        )
    finally:
        del detector
        gc.collect()
        torch = sys.modules.get("torch")
        if (
            name != "math"
            and args.device == "cuda"
            and torch
            and torch.cuda.is_initialized()
        ):
            torch.cuda.empty_cache()
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--binary", type=Path, default=Path("target/release/censor.exe")
    )
    parser.add_argument("--model-dir", type=Path, default=Path("models"))
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--detectors", nargs="+", choices=DETECTORS, default=DETECTORS)
    parser.add_argument("--out", required=True, type=Path, help="JSON report")
    parser.add_argument(
        "--fixtures", type=Path, help="keep paired PNG inputs in this directory"
    )
    parser.add_argument(
        "--holdout",
        action="store_true",
        help="24 subtler JPEG pairs on eight other scikit-image samples",
    )
    args = parser.parse_args()
    skipped = []
    pairs = list(holdout() if args.holdout else fixtures(skipped))
    for reason in skipped:
        print(reason, file=sys.stderr)
    methods = {}
    report = {
        "pairs": len(pairs),
        "skipped": skipped,
        "device": args.device,
        "binary": str(args.binary),
        "model_dir": str(args.model_dir),
        "methods": methods,
        "timing": "Wall seconds excluding fixture preparation and cleanup. Neural startup "
        "is import and load; math launches per example, so process startup "
        "cannot be separated (null).",
    }
    with tempfile.TemporaryDirectory() as tmp:
        root = args.fixtures or Path(tmp)
        if args.fixtures or "math" in args.detectors:
            for pair in pairs:
                folder = root / pair["id"]
                folder.mkdir(parents=True, exist_ok=True)
                for key in ("original", "mask", *LABELS):
                    pair[key].save(folder / f"{key}.png")
        for name in dict.fromkeys(args.detectors):
            methods[name] = evaluate(args, name, pairs, root)
            if not methods[name]["ok"]:
                print(
                    f"{name}: {methods[name].get('error', 'example failures; see JSON')}",
                    file=sys.stderr,
                )
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(
        json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )
    return int(any(not method["ok"] for method in methods.values()))


if __name__ == "__main__":
    sys.exit(main())
