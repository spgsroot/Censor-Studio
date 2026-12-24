"""Optional local artifact detectors. No network, installation or model fallback."""

import argparse
import gc
import hashlib
import json
import os
from pathlib import Path
import sys
import time

import numpy as np
from PIL import Image
import torch

# TorchScript is executable. Accept the tested official archives only.
MODELS = {
    "pal": (
        "pal.pt",
        "bca1b627252bfefbd44fbd47be36fdc67ffc0388fcb30059a5ee4e209ffb9e9b",
    ),
    "vst": (
        "vst.pt",
        "81879e89f10175bcdfcda4d7ec173e2c7746514a1f02ca12a837dc6c44e164d2",
    ),
    "hadm-l": (
        "HADM-L.pth",
        "3a495952778fbb9e67024d1fc48e49a5be55a21a58c608741ccb02c1dfd407f3",
    ),
    "hadm-g": (
        "HADM-G.pth",
        "0ea87ee8123a30c3c86f95630e3cf7c0f418cca6be62eb87b14a361a5c0a8a71",
    ),
}


def load_detector(name, model_dir, device):
    filename, digest = MODELS[name]
    path = Path(model_dir) / filename
    if not path.is_file():
        raise FileNotFoundError(f"{name}: missing local checkpoint {path}")
    if device == "auto":
        if torch.cuda.is_available():
            device = "cuda"
        elif name.startswith("hadm-") and torch.backends.mps.is_available():
            device = "mps"
        else:
            device = "cpu"
    if name == "vst" and device not in ("cuda", "cuda:0"):
        raise ValueError("The official PAL4VST export requires cuda:0")
    if name.startswith("hadm-"):
        # The training archives include optimizer state (~5.7 GB each). Preserve
        # lazy mmap loading and verify the variant; use --verify for a full hash.
        expected = 5733865413 if name == "hadm-l" else 5734160901
        if path.stat().st_size != expected:
            raise ValueError(f"{name}: wrong checkpoint variant or size")
        # The Rust caller uses Python -I and copies only these modules into a private directory.
        sys.path.insert(0, str(Path(__file__).resolve().parent))
        try:
            from hadm import Detector
        finally:
            sys.path.pop(0)
        return Detector(path, device)
    with path.open("rb") as f:
        if hashlib.file_digest(f, "sha256").hexdigest() != digest:
            raise ValueError(f"{name}: checkpoint SHA-256 mismatch")
        f.seek(0)
        return torch.jit.load(f, map_location=device).eval()


@torch.inference_mode()
def _pal(model, name, image):
    # PAL4Inpaint uses native size. Limit very large pages explicitly to cap peak memory.
    size = image.size
    if name == "vst":
        image = image.resize((512, 512), Image.Resampling.BICUBIC)
    elif max(size) > 1600:
        image = image.copy()
        image.thumbnail((1600, 1600), Image.Resampling.LANCZOS)
    x = torch.from_numpy(np.array(image, dtype=np.float32))
    x = (x - x.new_tensor([123.675, 116.28, 103.53])) / x.new_tensor(
        [58.395, 57.12, 57.375]
    )
    device = next(model.parameters()).device
    output = model(x.permute(2, 0, 1).unsqueeze(0).contiguous().to(device))
    channels = 2 if name == "pal" else 1
    if (
        output.shape != (1, channels, image.height, image.width)
        or not torch.isfinite(output).all()
    ):
        raise ValueError(f"{name}: invalid prediction {output.shape}")
    pred = output.argmax(1)[0] if name == "pal" else output[0, 0]
    binary = Image.fromarray((pred > 0).byte().cpu().numpy())
    return np.asarray(
        binary.resize(size, Image.Resampling.NEAREST), dtype=bool
    ), image.size


def _box(x, y, w, h):
    return dict(x=int(x), y=int(y), width=int(w), height=int(h))


def _pal_stats(model, name, image, active):
    binary, size = _pal(model, name, image)
    selected = binary & active
    y, x = np.nonzero(selected)
    # Tile the flagged pixels rather than drawing a single box across unrelated panels.
    tiles = []
    if x.size:
        stride = (image.width + 63) // 64
        ids, counts = np.unique((y // 64) * stride + x // 64, return_counts=True)
        for i in np.argsort(-counts)[:32]:
            yy, xx = divmod(int(ids[i]), stride)
            xx, yy = 64 * xx, 64 * yy
            tiles.append(
                dict(
                    bbox=_box(
                        xx, yy, min(image.width - xx, 64), min(image.height - yy, 64)
                    ),
                    support=int(counts[i]),
                )
            )
    return dict(
        score=float(x.size / active.sum()),
        flagged_pixels=int(x.size),
        full_image_pixels=int(binary.sum()),
        input_size=size,
        findings=tiles,
    )


def _hadm_stats(model, image, active):
    findings = []
    predictions = model(image)
    for p in predictions:
        x0, y0, x1, y1 = p["bbox"]
        l, t = max(0, int(x0)), max(0, int(y0))
        r, b = min(image.width, int(np.ceil(x1))), min(image.height, int(np.ceil(y1)))
        if r <= l or b <= t or not active[t:b, l:r].any():
            continue
        findings.append(
            dict(
                score=float(p["score"]), label=p["label"], bbox=_box(l, t, r - l, b - t)
            )
        )
    findings.sort(key=lambda f: -f["score"])
    return dict(
        score=findings[0]["score"] if findings else 0.0,
        findings=findings[:32],
        full_image_detections=len(predictions),
    )


@torch.inference_mode()
def inspect(detector, name, original, result, mask):
    if not (original.size == result.size == mask.size):
        raise ValueError("Input dimensions differ")
    active = np.asarray(mask.convert("L")) > 0
    if not active.any():
        raise ValueError("No active mask pixels; cannot compute regional model scores")
    if name in ("pal", "vst"):
        return _pal_stats(detector, name, result.convert("RGB"), active)
    return _hadm_stats(detector, result.convert("RGB"), active)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("original", "result", "mask"):
        p.add_argument(key, type=Path)
    default = (
        Path(os.environ.get("LOCALAPPDATA", Path.home() / ".local/share"))
        / "censor-studio/models/artifacts"
    )
    p.add_argument(
        "--model-dir", type=Path, default=os.environ.get("CENSOR_QA_MODELS", default)
    )
    p.add_argument("--device", default=os.environ.get("CENSOR_QA_DEVICE", "auto"))
    p.add_argument("--detectors", nargs="+", choices=MODELS, required=True)
    p.add_argument(
        "--verify",
        action="store_true",
        help="Also verify full HADM hashes before inference",
    )
    args = p.parse_args()
    if args.verify:
        for name in args.detectors:
            if name.startswith("hadm-"):
                filename, digest = MODELS[name]
                with (args.model_dir / filename).open("rb") as f:
                    if hashlib.file_digest(f, "sha256").hexdigest() != digest:
                        raise ValueError(f"{name}: checkpoint SHA-256 mismatch")
    original, result, mask = [
        Image.open(path).convert(mode)
        for path, mode in [
            (args.original, "RGB"),
            (args.result, "RGB"),
            (args.mask, "L"),
        ]
    ]
    reports = {}
    for name in dict.fromkeys(args.detectors):
        start = time.perf_counter()
        model = None
        try:
            model = load_detector(name, args.model_dir, args.device)
            reports[name] = inspect(model, name, original, result, mask)
            if name.startswith("hadm-"):
                reports[name]["device"] = str(model.device)
            reports[name]["elapsed_ms"] = round((time.perf_counter() - start) * 1000)
        except Exception as e:
            reports[name] = {"error": f"{type(e).__name__}: {str(e)[-700:]}"}
        finally:
            del model
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
    print(json.dumps(reports, allow_nan=False))
    return int(any("error" in r for r in reports.values()))


if __name__ == "__main__":
    sys.exit(main())
