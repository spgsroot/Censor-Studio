#!/usr/bin/env python3
"""Evaluate white-stroke detection on independent, neutral deterministic geometry.

Requires the already-used Pillow package. Never reads an external dataset. Saves
only generated geometry, masks and JSON beneath --output. CLI masks are restricted
to white_bar region boxes; other detector kinds are reported separately.
"""
import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import random
import subprocess
import tempfile
import time

from PIL import Image, ImageChops, ImageDraw, ImageFilter


SIZE = (640, 800)


def texture(style="weave", paper=216):
    """Analytic ink patterns, not pseudo-random or hashed pixel fixtures."""
    image = Image.new("RGB", SIZE, (paper,) * 3)
    draw = ImageDraw.Draw(image)
    if style == "weave":
        for x in range(-800, 640, 11):
            draw.line((x, 0, x + 800, 800), fill=(82,) * 3, width=2)
        for x in range(0, 1440, 17):
            draw.line((x, 0, x - 800, 800), fill=(143,) * 3, width=1)
    elif style == "dots":
        for y in range(3, 800, 9):
            for x in range(3 + (y // 9 % 2) * 4, 640, 9):
                draw.ellipse((x - 2, y - 2, x + 2, y + 2), fill=(78,) * 3)
    elif style == "contours":
        for radius in range(12, 1000, 9):
            draw.ellipse((290 - radius, 370 - radius, 290 + radius, 370 + radius),
                         outline=(92,) * 3, width=2)
    else:
        raise ValueError(style)
    return image


def strokes(image, *, centre=(320, 365), length=154, thickness=10, gap=18,
            count=4, angle=0, shade=255):
    """Rasterize the exact same polygons into the source and ground truth."""
    truth = Image.new("L", image.size)
    draw = ImageDraw.Draw(truth)
    radians = math.radians(angle)
    axis = (math.cos(radians), math.sin(radians))
    normal = (-axis[1], axis[0])
    for i in range(count):
        offset = (i - (count - 1) / 2) * (thickness + gap)
        corners = [(centre[0] + along * axis[0] + (offset + across) * normal[0],
                    centre[1] + along * axis[1] + (offset + across) * normal[1])
                   for along, across in [(-length / 2, -thickness / 2),
                                         (length / 2, -thickness / 2),
                                         (length / 2, thickness / 2 - 1),
                                         (-length / 2, thickness / 2 - 1)]]
        draw.polygon(corners, fill=255)
    image.paste((shade,) * 3, mask=truth)
    return truth


def fixtures(root):
    root.mkdir(parents=True, exist_ok=True)
    cases = []

    def save(name, image, truth=None, quality=None):
        suffix = ".jpg" if quality else ".png"
        path = root / (name + suffix)
        image.save(path, **({"quality": quality, "subsampling": 0} if quality else {}))
        truth = truth if truth is not None else Image.new("L", SIZE)
        truth_path = root / (name + ".truth.png")
        truth.save(truth_path)
        cases.append({"name": name, "path": path, "truth": truth_path,
                      "positive": truth.getbbox() is not None,
                      "sha256": hashlib.sha256(path.read_bytes()).hexdigest()})

    for name, style, settings, quality in [
        ("weave_standard", "weave", {}, None),
        ("dots_standard", "dots", {}, None),
        ("contours_standard", "contours", {}, None),
        ("thin_5_tilt_12", "weave", {"thickness": 5, "angle": 12}, None),
        ("thin_7_tilt_27", "dots", {"thickness": 7, "angle": 27}, None),
        ("tilt_minus_18", "contours", {"angle": -18}, None),
        ("sequential_gap_2", "dots", {"gap": 2}, None),
        ("sequential_gap_5", "weave", {"gap": 5}, None),
        ("edge_top", "dots", {"centre": (320, 47)}, None),
        ("edge_bottom", "weave", {"centre": (320, 753)}, None),
        ("off_white_240", "weave", {"shade": 240}, None),
        ("jpeg_white_q88", "dots", {}, 88),
        ("jpeg_off_white_q85", "contours", {"shade": 241}, 85),
    ]:
        image = texture(style)
        truth = strokes(image, **settings)
        save(name, image, truth, quality)

    image = texture("contours")
    truth = ImageChops.lighter(strokes(image, centre=(180, 260), length=126),
                               strokes(image, centre=(460, 530), length=126, angle=15))
    save("two_sequential_stacks", image, truth)
    for style in ("weave", "dots", "contours"):
        save("negative_" + style, texture(style))
    save("negative_blank", Image.new("RGB", SIZE, (255,) * 3))
    for paper in (240, 255):
        image = Image.new("RGB", SIZE, (paper,) * 3)
        draw = ImageDraw.Draw(image)
        for y in range(280, 441, 28):
            draw.rectangle((240, y, 400, y + 15), fill=(125,) * 3)
        save("negative_pale_hatching_" + str(paper), image)
    image = Image.new("RGB", SIZE)
    image.putdata([(236 + (x // 7 + y // 11) % 10,) * 3
                   for y in range(SIZE[1]) for x in range(SIZE[0])])
    draw = ImageDraw.Draw(image)
    for y in range(280, 441, 28):
        draw.rectangle((240, y, 400, y + 15), fill=(125,) * 3)
    save("negative_pale_hatching_variable", image)
    save("negative_pale_hatching_jpeg", image, quality=85)
    image = Image.new("RGB", SIZE, (255,) * 3)
    draw = ImageDraw.Draw(image)
    for y in range(150, 600, 32):
        draw.text((120, y), "NEUTRAL ENGINEERING SAMPLE 012345", fill=(30,) * 3)
    save("negative_text", image)
    image = texture("weave")
    draw = ImageDraw.Draw(image)
    for y in range(280, 421, 28):
        draw.text((245, y), "WHITE LABEL 012345", fill=(255,) * 3)
    save("negative_reverse_text", image)
    image = texture("dots")
    draw = ImageDraw.Draw(image)
    for y in (160, 340, 520, 700):
        draw.rectangle((0, y, 639, y + 15), fill=(255,) * 3)
    draw.rectangle((310, 0, 329, 799), fill=(255,) * 3)
    save("negative_panel_gutters", image)
    image = Image.new("RGB", SIZE, (92,) * 3)
    strokes(image)
    save("negative_clean_rules", image)
    return cases


def holdout_artwork(size, style, paper, seed):
    """Independent neutral diagrams; no development textures or external pixels."""
    rng = random.Random(seed)
    width, height = size
    image = Image.new("RGB", size, (paper,) * 3)
    draw = ImageDraw.Draw(image)
    unit = max(1, round(width / 320))
    if style == "ribbons":
        for y in range(-40 * unit, height + 40 * unit, 7 * unit):
            points = [(x, y + round(17 * unit * math.sin(x / (31 * unit) + seed)))
                      for x in range(0, width + 4 * unit, 4 * unit)]
            draw.line(points, fill=(rng.randrange(65, 180),) * 3, width=2 * unit)
    elif style == "tiles":
        step = 23 * unit
        for y in range(-step, height, step):
            for x in range(-step, width, step):
                offset = (y // step % 2) * step // 2
                draw.polygon([(x + offset, y), (x + offset + step, y),
                              (x + offset + step // 2, y + step)],
                             fill=(rng.randrange(90, min(paper, 220)),) * 3)
                draw.line((x + offset, y, x + offset + step // 2, y + step),
                          fill=(45,) * 3, width=unit)
    else:
        for _ in range(90):
            x, y = rng.randrange(width), rng.randrange(height)
            w, h = rng.randrange(9, 65) * unit, rng.randrange(7, 45) * unit
            draw.rectangle((x, y, x + w, y + h),
                           outline=(rng.randrange(45, 145),) * 3, width=2 * unit)
            draw.line((x, y + h // 2, x + w // 2, y + h // 2, x + w // 2, y + h),
                      fill=(rng.randrange(70, 170),) * 3, width=unit)
    return image


def holdout_fixtures(root):
    """Frozen v1 grid: 72 positives and their 72 identically encoded clean controls.

    These settings are declared independently of detector output. Once evaluated,
    this is a frozen validation set, not evidence about unseen natural artwork.
    """
    root.mkdir(parents=True, exist_ok=True)
    cases = []
    categories = ("artwork", "tilt", "boundaries", "light_background", "jpeg",
                  "scale", "thickness", "gaps", "count")
    for category in categories:
        for index in range(8):
            seed = 93017 + categories.index(category) * 100 + index
            scale = (0.45, 0.6, 0.75, 1, 1.15, 1.35, 1.6, 1.8)[index] if category == "scale" else 1
            size = tuple(round(value * scale) for value in SIZE)
            style = ("ribbons", "tiles", "circuits")[index % 3]
            paper = (232, 236, 240, 244, 246, 248, 250, 252)[index] if category == "light_background" else 208 + index % 3 * 9
            quality = (52, 60, 68, 75, 82, 88, 93, 97)[index] if category == "jpeg" else None
            settings = {"centre": (round(size[0] * 0.47), round(size[1] * 0.53)),
                        "length": round((133 + index * 3) * scale),
                        "thickness": max(3, round(9 * scale)),
                        "gap": max(1, round(15 * scale)), "count": 4,
                        "angle": (-11, 0, 9, 19, -23, 31, -7, 5)[index]}
            if category == "tilt":
                settings.update(angle=(-44, -36, -28, -14, 14, 28, 36, 44)[index],
                                gap=(5, 2, 11, 3, 7, 13, 2, 19)[index])
            elif category == "boundaries":
                x, y = ((0, .5), (1, .5), (.5, 0), (.5, 1),
                        (0, 0), (1, 0), (0, 1), (1, 1))[index]
                settings["centre"] = (round((size[0] - 1) * x), round((size[1] - 1) * y))
            elif category == "thickness":
                settings["thickness"] = (3, 4, 6, 8, 11, 15, 20, 27)[index]
            elif category == "gaps":
                settings["gap"] = (1, 2, 3, 4, 7, 12, 23, 37)[index]
            elif category == "count":
                settings["count"] = index + 1
            clean = holdout_artwork(size, style, paper, seed)
            marked = clean.copy()
            truth = strokes(marked, **settings)
            assert truth.getbbox() and ImageChops.difference(marked, clean).getbbox()
            pair = f"{category}_{index:02d}"
            for positive, image in ((True, marked), (False, clean)):
                name = pair + ("_white" if positive else "_clean")
                path = root / (name + (".jpg" if quality else ".png"))
                image.save(path, **({"quality": quality, "subsampling": 0} if quality else {}))
                truth_path = root / (name + ".truth.png")
                (truth if positive else Image.new("L", size)).save(truth_path)
                cases.append({"name": name, "path": path, "truth": truth_path,
                              "positive": positive, "category": category, "pair": pair,
                              "size": size, "seed": seed, "artwork": style, "paper": paper,
                              "jpeg_quality": quality, "strokes": settings,
                              "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
                              "truth_sha256": hashlib.sha256(truth_path.read_bytes()).hexdigest()})
    return cases


def score(truth, predicted):
    assert truth.size == predicted.size
    truth = truth.point(lambda value: 255 if value else 0)
    predicted = predicted.point(lambda value: 255 if value else 0)
    # The projection fallback can grow a stroke by one pixel at this scale.
    allowed = truth.filter(ImageFilter.MaxFilter(3))
    expected = truth.histogram()[255]
    marked = predicted.histogram()[255]
    tp = ImageChops.multiply(truth, predicted).histogram()[255]
    extra = ImageChops.subtract(predicted, allowed).histogram()[255]
    return {"truth_pixels": expected, "predicted_pixels": marked,
            "covered_pixels": tp, "outside_tolerance_pixels": extra,
            "recall": tp / expected if expected else None,
            "precision": tp / marked if marked else None,
            "precision_with_1px_tolerance": (marked - extra) / marked if marked else None}


def summarize(rows):
    positives = [row for row in rows if row["positive"]]
    controls = [row for row in rows if not row["positive"]]
    expected = sum(row["truth_pixels"] for row in rows)
    marked = sum(row["predicted_pixels"] for row in rows)
    covered = sum(row["covered_pixels"] for row in rows)
    extra = sum(row["outside_tolerance_pixels"] for row in rows)
    return {"positive_cases": len(positives), "clean_controls": len(controls),
            "positives_with_any_coverage": sum(row["covered_pixels"] > 0 for row in positives),
            "positives_recall_at_least_95pct": sum(row["recall"] >= .95 for row in positives),
            "positive_passes": sum(row["pass"] for row in positives),
            "controls_with_false_positives": sum(row["predicted_pixels"] > 0 for row in controls),
            "control_false_positive_pixels": sum(row["predicted_pixels"] for row in controls),
            "truth_pixels": expected, "predicted_pixels": marked, "covered_pixels": covered,
            "outside_tolerance_pixels": extra,
            "micro_recall": covered / expected if expected else None,
            "micro_precision": covered / marked if marked else None,
            "micro_precision_with_1px_tolerance": (marked - extra) / marked if marked else None}


def self_check():
    truth = Image.new("L", (7, 7))
    truth.putpixel((3, 3), 255)
    predicted = truth.copy()
    predicted.putpixel((4, 3), 1)
    predicted.putpixel((0, 0), 255)
    metrics = score(truth, predicted)
    assert metrics["recall"] == 1 and metrics["precision"] == 1 / 3
    assert metrics["outside_tolerance_pixels"] == 1
    assert metrics["precision_with_1px_tolerance"] == 2 / 3
    empty = Image.new("L", truth.size)
    assert score(empty, predicted)["outside_tolerance_pixels"] == 3
    assert score(truth, empty)["recall"] == 0
    assert score(empty, empty)["precision"] is None


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--binary", type=Path, default=Path("target/release/censor.exe"))
    parser.add_argument("--output", type=Path, default=Path("target/q2/white"))
    parser.add_argument("--label", default="current")
    parser.add_argument("--case", action="append", help="run only these named cases")
    parser.add_argument("--holdout", action="store_true",
                        help="frozen independent 72-pair holdout instead of the unchanged 26-case quick regression")
    args = parser.parse_args()
    self_check()
    root = args.output.resolve() / args.label
    root.mkdir(parents=True, exist_ok=True)
    root = Path(tempfile.mkdtemp(prefix="run-", dir=root))
    settings = root / "config"
    settings.mkdir()
    (settings / "config.json").write_text(json.dumps({
        "detection": {"use_model": False, "detect_mosaic": False},
        "output": {"save_mask": True, "save_overlay": False},
        "hooks": {"enabled": False, "hooks": []},
    }), encoding="utf-8")
    cases = (holdout_fixtures if args.holdout else fixtures)(root / "fixtures")
    if args.case:
        selected = set(args.case)
        unknown = selected - {case["name"] for case in cases}
        if unknown:
            parser.error("unknown cases: " + ", ".join(sorted(unknown)))
        cases = [case for case in cases if case["name"] in selected]
    commands, detected = [], {}
    started = time.monotonic()
    environment = dict(os.environ, CENSOR_CONFIG_DIR=str(settings))
    # Bound Windows command-line length and per-invocation detection time.
    for offset in range(0, len(cases), 16 if args.holdout else len(cases)):
        batch = cases[offset:offset + 16] if args.holdout else cases
        command = [str(args.binary.resolve()), "detect", *[str(case["path"]) for case in batch],
                   "--no-model", "--no-mosaic", "--grow", "0", "--blur", "0",
                   "--adaptive-mask", "false", "--min-area", "1", "--merge-gap", "0", "--json"]
        commands.append(command)
        completed = subprocess.run(command, env=environment, capture_output=True,
                                   text=True, encoding="utf-8", check=True, timeout=120)
        stem = f"cli-{offset // 16:02d}" if args.holdout else "cli"
        (root / (stem + ".json")).write_text(completed.stdout, encoding="utf-8")
        (root / (stem + ".stderr.txt")).write_text(completed.stderr, encoding="utf-8")
        detected.update({Path(item["path"]).name: item
                         for item in json.loads(completed.stdout)["detected"]})
    elapsed = time.monotonic() - started
    results = []
    for case in cases:
        item = detected[case["path"].name]
        truth = Image.open(case["truth"]).convert("L")
        white = [region for region in item["regions"] if region["kind"] == "white_bar"]
        boxes = Image.new("L", truth.size)
        draw = ImageDraw.Draw(boxes)
        for region in white:
            box = region["bbox"]
            draw.rectangle((box["x"], box["y"], box["x"] + box["width"] - 1,
                            box["y"] + box["height"] - 1), fill=255)
        mask_path = item.get("mask_path")
        if mask_path:
            with Image.open(mask_path) as saved:
                prediction = ImageChops.multiply(saved.convert("L"), boxes)
        else:
            if white:
                raise RuntimeError(f"{case['name']}: white regions without a saved mask")
            prediction = Image.new("L", truth.size)
        metrics = score(truth, prediction)
        passed = ((metrics["recall"] >= 0.95 and metrics["outside_tolerance_pixels"] == 0)
                  if case["positive"] else metrics["predicted_pixels"] == 0)
        row = {**{key: value for key, value in case.items() if key not in ("path", "truth")},
               **metrics, "white_regions": len(white),
               "other_regions": [region["kind"] for region in item["regions"] if region not in white],
               "pass": passed}
        results.append(row)
        print(f"{case['name']:<30} recall={metrics['recall']} extra={metrics['outside_tolerance_pixels']} "
              f"white_regions={len(white)} {'PASS' if passed else 'FAIL'}")
    categories = {category: summarize([row for row in results
                                      if row.get("category", "development") == category])
                  for category in sorted({row.get("category", "development") for row in results})}
    report = {"design": "neutral-white-holdout-v1" if args.holdout else "neutral-white-geometry-v1",
              "binary": str(args.binary.resolve()),
              "binary_sha256": hashlib.sha256(args.binary.read_bytes()).hexdigest(),
              "command": commands if args.holdout else commands[0], "seconds": elapsed,
              "scope": "CLI merged mask restricted to white_bar boxes; no model, mosaic, dataset or inpainting",
              "interpretation": "Coverage is positive truth-pixel recall; precision counts all predicted pixels, "
                                "including matched clean controls. Pixel precision is synthetic, not a natural-data "
                                "estimate. One-pixel tolerance is reported separately from exact precision. "
                                "Holdout settings are frozen; detector changes must not tune this grid.",
              "summary": summarize(results), "categories": categories,
              "passed": sum(row["pass"] for row in results), "total": len(results), "cases": results}
    (root / "report.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    for category, summary in categories.items():
        print(f"{category}: coverage={summary['micro_recall']} "
              f"precision={summary['micro_precision']} "
              f"controls_fp={summary['controls_with_false_positives']}/{summary['clean_controls']}")
    print(f"{report['passed']}/{report['total']} passed; {elapsed:.3f}s; {root / 'report.json'}")
    raise SystemExit(int(report["passed"] != report["total"]))


if __name__ == "__main__":
    main()
