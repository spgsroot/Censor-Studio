"""Single-image HADM-L/G inference from the official wangkaihong/HADM checkpoints.

Implements the demo_local/demo_global EVA02-L + Cascade R-CNN configurations.
Only EMA tensors are retained; neither Detectron2 nor training code is needed.
"""

import math
from io import BytesIO
from pathlib import Path

import torch
from PIL import Image
from torch.nn import functional as F
from torchvision.ops import nms, roi_align
from torchvision.transforms.functional import pil_to_tensor


_LOCAL = ("face", "torso", "arm", "leg", "hand", "feet")
_GLOBAL = tuple(
    f"human {issue} {part}"
    for issue in ("missing", "with extra")
    for part in ("arm", "face", "feet", "hand", "leg", "torso")
)


class _IgnoredMetadata:
    """Inert replacement for optimizer configuration objects, never imported."""

    def __init__(self, *args):
        pass

    def __setstate__(self, state):
        pass


def _load_ema(path):
    # The training optimizer contains an OmegaConf ListConfig for Adam betas.
    # Resolve even its nested type references to a no-op, not real constructors.
    names = (
        "omegaconf.listconfig.ListConfig",
        "omegaconf.base.ContainerMetadata",
        "omegaconf.nodes.AnyNode",
        "omegaconf.base.Metadata",
        "typing.Any",
        "collections.defaultdict",
        "builtins.list",
        "builtins.dict",
        "builtins.int",
    )
    with torch.serialization.safe_globals([(_IgnoredMetadata, name) for name in names]):
        state = torch.load(path, weights_only=True, mmap=True, map_location="cpu")
    return state["ema_state"]


def _decode(boxes, delta, width, height, xy_weight=1, wh_weight=1):
    size = boxes[:, 2:] - boxes[:, :2]
    center = boxes[:, :2] + size * 0.5 + size * (delta[:, :2] / xy_weight)
    scale = (delta[:, 2:] / wh_weight).clamp(max=math.log(1000 / 16))
    radius = size * scale.exp() * 0.5
    result = torch.cat((center - radius, center + radius), dim=1)
    result[:, 0::2].clamp_(0, width)
    result[:, 1::2].clamp_(0, height)
    return result


def _rotate(x, cos, sin):
    even, odd = x.unflatten(-1, (-1, 2)).unbind(-1)
    rotated = torch.stack((-odd, even), dim=-1).flatten(-2)
    return (x * cos + rotated * sin).to(x.dtype)


class Detector:
    def __init__(self, path: Path, device: str):
        self.device = torch.device(device)
        state = _load_ema(path)
        classes = state["roi_heads.box_predictor.0.cls_score.bias"].numel() - 1
        self.labels = {6: _LOCAL, 12: _GLOBAL}[classes]
        # Compress only transformer projections on CUDA. Residuals, SwiGLU
        # products, normalization, pyramid, proposal and box heads stay FP32.
        self.dtype = torch.float16 if self.device.type == "cuda" else torch.float32
        self.w = {}
        for key, value in state.items():
            projection = key.startswith("backbone.net.blocks.") and (
                ".attn." in key or ".mlp.w" in key
            )
            self.w[key] = value.to(
                self.device, dtype=self.dtype if projection else torch.float32
            )

    def _input(self, image):
        rgb = image.convert("RGB")
        if image.format != "JPEG":
            # The release expects JPEG inputs but does not prescribe quality.
            buf = BytesIO()
            rgb.save(buf, format="JPEG", quality=95)
            with Image.open(buf) as jpeg:
                rgb = jpeg.convert("RGB")
        scale = 1024 / max(rgb.size)
        width, height = (max(1, int(n * scale + 0.5)) for n in rgb.size)
        rgb = rgb.resize((width, height), Image.Resampling.BILINEAR)
        # DefaultInferencer receives read_image(..., format='BGR') unchanged.
        x = pil_to_tensor(rgb).flip(0).to(self.device, dtype=torch.float32)
        x = (x - self.w["pixel_mean"]) / self.w["pixel_std"]
        return F.pad(x[None], (0, 1024 - width, 0, 1024 - height)), width, height

    def _norm(self, x, name):
        return F.layer_norm(
            x, (x.size(-1),), self.w[name + ".weight"], self.w[name + ".bias"], 1e-6
        )

    def _channel_norm(self, x, name):
        return self._norm(x.movedim(1, -1), name).movedim(-1, 1)

    def _linear(self, x, name):
        return F.linear(x, self.w[name + ".weight"], self.w[name + ".bias"])

    def _conv(self, x, name, stride=1, padding=0):
        return F.conv2d(
            x, self.w[name + ".weight"], self.w.get(name + ".bias"), stride, padding
        )

    def _upsample(self, x, name):
        return F.conv_transpose2d(
            x, self.w[name + ".weight"], self.w[name + ".bias"], stride=2
        )

    def _attention(self, x, name, windowed):
        if windowed:
            # 64x64 tokens -> 4x4 independent windows of 16x16 tokens.
            x = x.reshape(4, 16, 4, 16, 1024).transpose(1, 2).reshape(16, 256, 1024)
        else:
            x = x.reshape(1, 4096, 1024)
        rope = "backbone.net.rope_win." if windowed else "backbone.net.rope_glb."
        cos, sin = self.w[rope + "freqs_cos"], self.w[rope + "freqs_sin"]

        def project(key):
            y = F.linear(
                x, self.w[name + key + "_proj.weight"], self.w.get(name + key + "_bias")
            )
            return y.unflatten(-1, (16, 64)).transpose(1, 2)

        q = _rotate(project("q"), cos, sin)
        k = _rotate(project("k"), cos, sin)
        v = project("v")
        # Bound attention workspace even when a fused SDPA kernel is unavailable.
        parts = [
            F.scaled_dot_product_attention(chunk, k, v) for chunk in q.split(512, dim=2)
        ]
        y = torch.cat(parts, dim=2).transpose(1, 2).flatten(2)
        y = self._linear(y, name + "proj")
        if windowed:
            y = y.reshape(4, 4, 16, 16, 1024).transpose(1, 2)
        return y.reshape(1, 64, 64, 1024).float()

    def _backbone(self, image):
        x = self._conv(image, "backbone.net.patch_embed.proj", stride=16)
        pos = self.w["backbone.net.pos_embed"][:, 1:].reshape(1, 14, 14, 1024)
        pos = F.interpolate(
            pos.movedim(-1, 1), size=(64, 64), mode="bicubic", align_corners=False
        )
        x = (x + pos).movedim(1, -1)
        for i in range(24):
            block = f"backbone.net.blocks.{i}."
            y = self._norm(x, block + "norm1").to(self.dtype)
            x = x + self._attention(y, block + "attn.", i % 3 != 2)
            y = self._norm(x, block + "norm2").to(self.dtype)
            mlp = block + "mlp."
            gate = F.silu(self._linear(y, mlp + "w1").float())
            hidden = gate * self._linear(y, mlp + "w2").float()
            hidden = self._norm(hidden, mlp + "ffn_ln").to(self.dtype)
            x = x + self._linear(hidden, mlp + "w3").float()
        return x.movedim(-1, 1)

    def _pyramid(self, x):
        features = []
        for level, first in enumerate((4, 1, 0, 1), start=2):
            prefix = f"backbone.simfp_{level}."
            y = x
            if level in (2, 3):
                y = self._upsample(x, prefix + "0")
                if level == 2:
                    y = F.gelu(self._channel_norm(y, prefix + "1"))
                    y = self._upsample(y, prefix + "3")
            elif level == 5:
                y = F.max_pool2d(x, 2)
            for pad in (0, 1):
                name = prefix + str(first + pad)
                y = self._channel_norm(self._conv(y, name, padding=pad), name + ".norm")
            features.append(y)
        features.append(F.max_pool2d(features[-1], 1, stride=2))
        return features

    def _proposals(self, features, width, height):
        prefix = "proposal_generator.rpn_head."
        all_boxes, all_scores = [], []
        for i, feature in enumerate(features):
            x = F.relu(self._conv(feature, prefix + "conv.conv0", padding=1))
            x = F.relu(self._conv(x, prefix + "conv.conv1", padding=1))
            logits = (
                self._conv(x, prefix + "objectness_logits").movedim(1, -1).flatten()
            )
            scores, idx = logits.topk(min(1000, logits.numel()))
            deltas = (
                self._conv(x, prefix + "anchor_deltas")
                .movedim(1, -1)
                .reshape(-1, 4)[idx]
            )
            # H,W,anchor ordering; offset zero, strides 4 through 64.
            cells = self.w[f"proposal_generator.anchor_generator.cell_anchors.{i}"]
            location = idx // len(cells)
            col, row = location % x.size(3), location // x.size(3)
            shift = torch.stack((col, row, col, row), dim=1) * (4 << i)
            anchors = cells[idx % len(cells)] + shift
            boxes = _decode(anchors, deltas, width, height)
            valid = (boxes[:, 2:] > boxes[:, :2]).all(dim=1)
            boxes, scores = boxes[valid], scores[valid]
            keep = nms(boxes, scores, 0.7)
            all_boxes.append(boxes[keep])
            all_scores.append(scores[keep])
        order = torch.cat(all_scores).argsort(descending=True)[:1000]
        return torch.cat(all_boxes)[order]

    def _pool(self, features, boxes):
        size = (boxes[:, 2:] - boxes[:, :2]).prod(dim=1).sqrt()
        levels = (4 + torch.log2(size / 224 + 1e-8)).floor().clamp(2, 5)
        pooled = boxes.new_empty((len(boxes), 256, 7, 7))
        for level in range(2, 6):
            idx = torch.where(levels == level)[0]
            if idx.numel():
                pooled[idx] = roi_align(
                    features[level - 2],
                    [boxes[idx]],
                    7,
                    spatial_scale=1 / (2**level),
                    sampling_ratio=0,
                    aligned=True,
                )
        return pooled

    def _cascade(self, features, boxes, width, height):
        scores = []
        for stage in range(3):
            head = f"roi_heads.box_head.{stage}."
            predictor = f"roi_heads.box_predictor.{stage}."
            x = self._pool(features, boxes)
            for i in range(1, 5):
                name = head + f"conv{i}"
                x = F.relu(
                    self._channel_norm(self._conv(x, name, padding=1), name + ".norm")
                )
            x = F.relu(self._linear(x.flatten(1), head + "fc1"))
            logits = self._linear(x, predictor + "cls_score")
            probs = (
                logits.sigmoid() if self.labels == _GLOBAL else logits.softmax(dim=1)
            )
            scores.append(probs[:, :-1])
            delta = self._linear(x, predictor + "bbox_pred")
            boxes = _decode(
                boxes, delta, width, height, 10 * (stage + 1), 5 * (stage + 1)
            )
        return boxes, torch.stack(scores).mean(0)

    @torch.inference_mode()
    def __call__(self, image: Image.Image) -> list[dict]:
        x, width, height = self._input(image)
        features = self._pyramid(self._backbone(x))
        proposals = self._proposals(features, width, height)
        if not len(proposals):
            return []
        boxes, scores = self._cascade(features, proposals, width, height)
        rows, labels = torch.where(scores >= 0.05)
        boxes, scores = boxes[rows], scores[rows, labels]
        # Disjoint coordinate ranges make NMS independent per label.
        keep = nms(boxes + labels[:, None] * 1025, scores, 0.5)[:100]
        boxes = boxes[keep]
        boxes[:, 0::2].mul_(image.width / width).clamp_(0, image.width)
        boxes[:, 1::2].mul_(image.height / height).clamp_(0, image.height)
        return [
            {"bbox": box, "score": score, "label": self.labels[label]}
            for box, score, label in zip(
                boxes.tolist(), scores[keep].tolist(), labels[keep].tolist()
            )
            if box[2] > box[0] and box[3] > box[1]
        ]
