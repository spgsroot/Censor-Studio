"""Small external validation run. Downloads selected ranges of the public HAD archive (not model files)."""

import argparse, os, io, json, zipfile, subprocess, gc
from pathlib import Path

import artifact_models as am
import torch, numpy as np
from PIL import Image

url = "https://www.dropbox.com/scl/fi/823u0q183t0oamaxcg4qv/human_artifact_dataset.zip?rlkey=nbz2vvg14av43h66ac1p7kbvb&st=9e8q0gcf&dl=1"
size, cd = 8802749827, 8790526480
ranges = []


def fetch(a, b):
    ranges.append([a, b - 1])
    if b <= a or sum(y - x + 1 for x, y in ranges) > 40_000_000:
        raise ValueError("HAD layout has changed: range budget exceeded")
    data = subprocess.check_output(
        [
            "curl",
            "-fsSL",
            "--proto",
            "=https",
            "--max-filesize",
            str(b - a),
            "-r",
            f"{a}-{b - 1}",
            "-w",
            "%{http_code}",
            url,
        ]
    )
    if data[-3:] != b"206" or len(data) != b - a + 3:
        raise ValueError("HAD server did not honor range")
    return data[:-3]


class Sparse:
    pos = 0

    def __init__(self):
        self.parts = {cd: fetch(cd, size)}

    def seekable(self):
        return True

    def tell(self):
        return self.pos

    def seek(self, n, w=0):
        self.pos = (0, self.pos, size)[w] + n
        return self.pos

    def read(self, n=-1):
        p = self.pos
        end = size if n < 0 else min(p + n, size)
        for start, data in self.parts.items():
            if start <= p <= end <= start + len(data):
                self.pos = end
                return data[p - start : end - start]
        raise ValueError((p, end))


def sample():
    f = Sparse()
    with zipfile.ZipFile(f) as z:
        files = sorted(z.infolist(), key=lambda i: i.header_offset)
        imgs = [
            i
            for i in files
            if "/images/val_ALL/" in i.filename
            and i.filename.endswith((".jpg", ".png"))
        ][:50]
        anns = [
            z.getinfo(
                i.filename.replace("/images/", "/annotations/").rsplit(".", 1)[0]
                + ".json"
            )
            for i in imgs
        ]
        assert len(imgs) == 50
        for group in (imgs, anns):
            a = min(i.header_offset for i in group)
            b = max(i._end_offset for i in group)
            assert all(
                i.filename.rpartition("/")[0] == group[0].filename.rpartition("/")[0]
                for i in files
                if a <= i.header_offset < b
            )
            f.parts[a] = fetch(a, b)
        return [
            (Path(i.filename).stem, z.read(i), json.loads(z.read(j)))
            for i, j in zip(imgs, anns)
        ]


parts = "face torso arm leg hand feet".split()
tags = {
    f"human {issue} {part}" for issue in ("missing", "with extra") for part in parts
}


def boxes(d):
    local = [a["bbox"] for a in d["annotation"] if a["body_parts"] in parts]
    glob = [h["bbox"] for h in d["human"] for t in h["tag"] if t in tags]
    return {
        "any": [a["bbox"] for a in d["annotation"]] + glob,
        "local": local,
        "global": glob,
    }


def raster(rects, shape):
    mask = np.zeros(shape, bool)
    for x, y, u, v in rects:
        l, t = max(0, int(min(x, u))), max(0, int(min(y, v)))
        r, b = max(0, int(np.ceil(max(x, u)))), max(0, int(np.ceil(max(y, v))))
        mask[t:b, l:r] = True
    return mask


def evaluate(args):
    data = sample()
    rows = {
        key: {"boxes": {k: len(v) for k, v in boxes(d).items()}} for key, _, d in data
    }
    assert len(rows) == 50
    report = {"ranges_inclusive": ranges, "rows": rows, "summary": {}}
    torch.manual_seed(0)
    for name in ("hadm-l", "hadm-g", "pal", "vst"):
        print(name, flush=True)
        model = am.load_detector(name, args.model_dir, "cuda")
        for key, raw, d in data:
            im = Image.open(io.BytesIO(raw)).convert("RGB")
            assert im.size == (d["image"]["width"], d["image"]["height"])
            shape = (im.height, im.width)
            if name.startswith("hadm"):
                stats = am.inspect(model, name, im, im, Image.new("L", im.size, 255))
                score = stats["score"]
                pred = np.zeros(shape, bool)
                if stats["findings"]:
                    p = stats["findings"][0]["bbox"]
                    x, y = p["x"], p["y"]
                    pred[y : y + p["height"], x : x + p["width"]] = True
            else:
                pred, _ = am._pal(model, name, im)
                score = float(pred.mean())
            out = rows[key][name] = {"score": score, "pixels": int(pred.sum())}
            for k, rects in boxes(d).items():
                gt = raster(rects, shape)
                if rects:
                    assert gt.any()
                    out[k] = [int(gt.sum()), int((gt & pred).sum())]
        del model
        gc.collect()
        torch.cuda.empty_cache()
        summary = report["summary"][name] = {}
        for k in ("any", "local", "global"):
            pos = [r[name] for r in rows.values() if r["boxes"][k]]
            neg = [r[name] for r in rows.values() if not r["boxes"][k]]
            delta = [a["score"] - b["score"] for a in pos for b in neg]
            assert delta
            ious = [a[k][1] / (a[k][0] + a["pixels"] - a[k][1]) for a in pos]
            summary[k] = dict(
                positive=len(pos),
                negative=len(neg),
                pairs=len(delta),
                ties=delta.count(0),
                auc=(sum(x > 0 for x in delta) + 0.5 * delta.count(0)) / len(delta),
                mean_positive_iou=sum(ious) / len(pos),
                iou_ge_025=sum(x >= 0.25 for x in ious),
                positive_nonzero=sum(a["score"] > 0 for a in pos),
                negative_nonzero=sum(a["score"] > 0 for a in neg),
            )
        print(summary, flush=True)
    args.out.write_text(json.dumps(report, indent=2, allow_nan=False), encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument(
        "--model-dir",
        type=Path,
        default=Path(os.environ.get("LOCALAPPDATA", "."))
        / "censor-studio/models/artifacts",
    )
    evaluate(parser.parse_args())
