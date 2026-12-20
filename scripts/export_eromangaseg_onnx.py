#!/usr/bin/env python3
"""Export and verify the pinned, local Er0mangaSeg TorchScript model; no downloads."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import subprocess
import sys
import tempfile
import time
from pathlib import Path

REVISION = "2f1d5210459c751ed716b4887be906dffbb4f034"
MODEL_SHA256 = "e547a53751687f1df3cba6249fa33e93c987136d8d461f35e1fca0e87b4cbcc0"
SHAPE = (1, 3, 1024, 1024)
OPSET = 18


def probability_model(path: Path):
    import torch

    class Probability(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.model = torch.jit.load(str(path), map_location="cpu").eval()

        def forward(self, image):
            probability = torch.softmax(self.model(image), dim=1)[:, 1:2]
            return torch.nn.functional.interpolate(
                probability, size=(1024, 1024), mode="bilinear", align_corners=False
            )

    return torch.jit.script(Probability().eval())


def export(model: Path, output: Path, threads: int) -> None:
    import onnx
    import torch
    from torch.onnx import symbolic_helper

    @symbolic_helper.parse_args("v", "is")
    def adaptive_avg_pool2d(graph, value, output_size):
        shape = symbolic_helper._get_tensor_sizes(value)
        if shape is None or any(size is None for size in shape[-2:]):
            raise ValueError("Exact adaptive pooling requires static spatial dimensions")
        height, width = shape[-2:]
        out_height, out_width = output_size

        def constant(values):
            return graph.op("Constant", value_t=torch.tensor(values, dtype=torch.int64))

        rows = []
        for row in range(out_height):
            columns = []
            for column in range(out_width):
                # PyTorch's adaptive bins overlap when 32 is not divisible by 3/6.
                starts = [row * height // out_height, column * width // out_width]
                ends = [
                    ((row + 1) * height + out_height - 1) // out_height,
                    ((column + 1) * width + out_width - 1) // out_width,
                ]
                region = graph.op(
                    "Slice", value, constant(starts), constant(ends), constant([2, 3])
                )
                columns.append(
                    graph.op("ReduceMean", region, constant([2, 3]), keepdims_i=1)
                )
            rows.append(graph.op("Concat", *columns, axis_i=3))
        result = graph.op("Concat", *rows, axis_i=2)
        return result.setType(value.type().with_sizes([*shape[:-2], *output_size]))

    torch.set_num_threads(threads)
    torch.onnx.register_custom_op_symbolic("aten::adaptive_avg_pool2d", adaptive_avg_pool2d, OPSET)
    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = output.with_suffix(".partial.onnx")
    try:
        with torch.inference_mode():
            torch.onnx.export(
                probability_model(model),
                (torch.zeros(SHAPE, dtype=torch.float32),),
                str(temporary),
                input_names=["image"],
                output_names=["probability"],
                opset_version=OPSET,
                dynamo=False,
                external_data=False,
            )
        exported = onnx.load(temporary)
        onnx.checker.check_model(exported)
        for value, expected in (
            (exported.graph.input[0], SHAPE),
            (exported.graph.output[0], (1, 1, 1024, 1024)),
        ):
            tensor = value.type.tensor_type
            assert tensor.elem_type == onnx.TensorProto.FLOAT
            assert tuple(d.dim_value for d in tensor.shape.dim) == expected
        assert len(exported.graph.input) == len(exported.graph.output) == 1
        onnx.helper.set_model_props(
            exported,
            {
                "source_sha256": MODEL_SHA256,
                "source_revision": REVISION,
                "input": "FP32 NCHW RGB; (RGB[0..255]-[123.675,116.28,103.53])/[58.395,57.12,57.375]; zero-pad AFTER normalization",
                "output": "softmax(logits, dim=1)[:,1:2]; bilinear 1024x1024 align_corners=false; no crop or threshold",
                "distribution": "Local export only; weight redistribution rights not confirmed",
            },
        )
        onnx.save(exported, temporary)
        temporary.replace(output)
    finally:
        torch.onnx.unregister_custom_op_symbolic("aten::adaptive_avg_pool2d", OPSET)
        temporary.unlink(missing_ok=True)


def synthetic_input():
    import numpy as np

    # A portrait gradient, checkerboard and rectangles, with normalized zero padding.
    height, width = 1024, 736
    y, x = np.indices((height, width), dtype=np.float32)
    rgb = np.stack((255 * x / (width - 1), 255 * y / (height - 1), (x // 32 + y // 32) % 2 * 255))
    rgb[:, 160:192, 96:640] = 0
    rgb[:, 640:672, 96:640] = 255
    result = np.zeros(SHAPE, dtype=np.float32)
    mean = np.array([123.675, 116.28, 103.53], dtype=np.float32)[:, None, None]
    std = np.array([58.395, 57.12, 57.375], dtype=np.float32)[:, None, None]
    result[0, :, :height, :width] = (rgb - mean) / std
    return result


def worker(runtime: str, model: Path, result: Path, threads: int) -> None:
    import numpy as np
    import psutil

    image = synthetic_input()
    if runtime == "torch":
        import torch

        torch.set_num_threads(threads)
        network = probability_model(model)
        tensor = torch.from_numpy(image)
        with torch.inference_mode():
            network(tensor)  # Warm up separately from the measured CPU run.
            started = time.perf_counter()
            probability = network(tensor).numpy()
            seconds = time.perf_counter() - started
        version = torch.__version__
    else:
        import onnxruntime as ort

        options = ort.SessionOptions()
        options.intra_op_num_threads = threads
        options.inter_op_num_threads = 1
        options.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
        network = ort.InferenceSession(str(model), sess_options=options, providers=["CPUExecutionProvider"])
        network.run(None, {"image": image})
        started = time.perf_counter()
        probability = network.run(None, {"image": image})[0]
        seconds = time.perf_counter() - started
        version = ort.__version__
    assert probability.shape == (1, 1, 1024, 1024)
    assert probability.dtype == np.float32 and np.isfinite(probability).all()
    assert probability.min() >= 0 and probability.max() <= 1
    memory = psutil.Process().memory_info()
    if sys.platform == "win32":
        peak = memory.peak_wset
    else:
        import resource

        peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        if sys.platform != "darwin":
            peak *= 1024
    np.save(result, probability)
    print(json.dumps({"version": version, "cpu_seconds": seconds, "peak_process_rss_bytes": peak}))


def verify(model: Path, output: Path, threads: int) -> dict:
    import numpy as np

    report = {}
    with tempfile.TemporaryDirectory(prefix="eromangaseg-verify-", dir=output.parent) as directory:
        directory = Path(directory)
        for runtime, path in (("torch", model), ("onnxruntime", output)):
            result = directory / f"{runtime}.npy"
            completed = subprocess.run(
                [sys.executable, str(Path(__file__).resolve()), "--_worker", runtime,
                 "--model", str(path), "--output", str(result), "--threads", str(threads)],
                check=True, capture_output=True, text=True,
            )
            report[runtime] = json.loads(completed.stdout)
        reference = np.load(directory / "torch.npy")
        actual = np.load(directory / "onnxruntime.npy")
        error = np.abs(reference - actual)
        report["equivalence"] = {
            "max_absolute_error": float(error.max()),
            "mean_absolute_error": float(error.mean()),
            "atol": 1e-4,
            "rtol": 1e-4,
        }
        np.testing.assert_allclose(actual, reference, atol=1e-4, rtol=1e-4)
    report["threads"] = threads
    report["warmup_runs"] = report["measured_runs"] = 1
    report["memory_scope"] = "Isolated process peak RSS including imports, model/session load, warmup and inference"
    report["synthetic_input"] = "1024x736 RGB gradients/checkerboard/rectangles; normalized then right-zero-padded to 1024x1024"
    return report


def main() -> None:
    repository = Path(__file__).resolve().parents[1]
    local = Path(os.environ.get("LOCALAPPDATA", Path.home() / ".local" / "share"))
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, default=local / "koharu" / "packages" / "eromanga-seg" / REVISION / "model.pt")
    parser.add_argument("--output", type=Path, default=repository / "target" / "onnx" / "models" / "eromanga-seg" / "model.onnx")
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--_worker", choices=("torch", "onnxruntime"), help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.threads < 1:
        parser.error("--threads must be positive")
    if args._worker:
        worker(args._worker, args.model, args.output, args.threads)
        return
    with args.model.open("rb") as source:
        digest = hashlib.file_digest(source, "sha256").hexdigest()
    if digest != MODEL_SHA256:
        raise ValueError(f"Pinned local TorchScript SHA-256 mismatch: {digest}")
    export(args.model, args.output, args.threads)
    report = verify(args.model, args.output, args.threads)
    with args.output.open("rb") as source:
        report["onnx_sha256"] = hashlib.file_digest(source, "sha256").hexdigest()
    report["source_sha256"] = digest
    report["onnx_bytes"] = args.output.stat().st_size
    report["output"] = str(args.output.resolve())
    report["opset"] = OPSET
    encoded = json.dumps(report, indent=2)
    args.output.with_suffix(".verification.json").write_text(encoded + "\n", encoding="utf-8")
    print(encoded)


if __name__ == "__main__":
    main()
