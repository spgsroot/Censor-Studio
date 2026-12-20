"""Deterministically transplant pinned LaMa-Manga SafeTensors into Carve's ONNX graph.

Build dependencies: numpy, onnx, safetensors (no torch or pickle).
--self-test additionally needs torch and onnxruntime, and uses synthetic pixels only.
Reference: koharu-rs/koharu@3b83dab22345d70d4b403b771dd952760c301e32,
crates/koharu-ml/src/lama/model.rs (18 FFC blocks, orthonormal real FFT).
"""

import argparse
import hashlib
from pathlib import Path
import tempfile

import numpy as np
import onnx
from onnx import numpy_helper
from safetensors import safe_open

WEIGHTS_SHA256 = 'a790515e9da839b8d89af7d565ceb110d908b7d6fbdb991f2acb2ec7d9b08bdb'
TEMPLATE_SHA256 = '1faef5301d78db7dda502fe59966957ec4b79dd64e16f03ed96913c7a4eb68d6'
REVISION = 'f91c85b26913b3e83f9877867b4c336da3675238'


def digest(path: Path) -> str:
    with path.open('rb') as source:
        return hashlib.file_digest(source, 'sha256').hexdigest()


def export(weights: Path, template: Path, output: Path) -> Path:
    """Export FP32 image [N,3,512,512], mask [N,1,512,512] to RGB 0..255.

    image is 0..1, mask is binary (1 replaces pixels); output includes unmasked
    source pixels. Both pinned inputs are verified before parsing. Every learned
    initializer is replaced, including convolutions with folded batch norms.
    """
    weights, template, output = Path(weights), Path(template), Path(output)
    if output.resolve() in (weights.resolve(), template.resolve()):
        raise ValueError('Output must not overwrite an export input')
    for path, expected in ((weights, WEIGHTS_SHA256), (template, TEMPLATE_SHA256)):
        if digest(path) != expected:
            raise ValueError(f'Pinned LaMa export input SHA256 mismatch: {path}')
    model = onnx.load(template, load_external_data=False)
    initializers = {tensor.name: tensor for tensor in model.graph.initializer}
    replaced, consumed = set(), set()
    with safe_open(str(weights), framework='numpy') as state:
        def tensor(name):
            value = state.get_tensor(name)
            if value.dtype != np.float32 or not np.isfinite(value).all():
                raise ValueError(f'Invalid FP32 model tensor: {name}')
            consumed.add(name)
            return value

        def replace(name, value):
            target = initializers[name]
            if list(value.shape) != list(target.dims) or name in replaced:
                raise ValueError(f'Unexpected template initializer: {name}')
            target.CopyFrom(numpy_helper.from_array(value, name))
            replaced.add(name)

        for name in initializers:
            if name.startswith('model.generator.'):
                replace(name, tensor(name.removeprefix('model.generator.')))
        for node in model.graph.node:
            if node.op_type != 'Conv' or not node.input[1].startswith('onnx::Conv_'):
                continue
            parts = []
            for part in node.name.removeprefix('/generator/model/').removesuffix('/Conv').split('/'):
                # Torch exporter repeats Sequential member names: conv1/conv1.0.
                if parts and part.startswith(parts[-1] + '.'):
                    parts.pop()
                parts.append(part)
            prefix = '.'.join(parts)
            if prefix.endswith(('.convl2l', '.convl2g')):
                bn = prefix.rsplit('.ffc.', 1)[0] + ('.bn_l' if prefix.endswith('convl2l') else '.bn_g')
            elif prefix.endswith('.conv1.0'):
                bn = prefix[:-1] + '1'
            elif prefix.endswith('.conv_layer'):
                bn = prefix.rsplit('.', 1)[0] + '.bn'
            else:
                raise ValueError(f'Unknown folded batch norm: {node.name}')
            scale = tensor(bn + '.weight') / np.sqrt(tensor(bn + '.running_var') + np.float32(1e-5))
            replace(node.input[1], tensor(prefix + '.weight') * scale[:, None, None, None])
            replace(node.input[2], tensor(bn + '.bias') - tensor(bn + '.running_mean') * scale)
        inference_keys = {name for name in state.keys() if not name.endswith('.num_batches_tracked')}
        if consumed != inference_keys or replaced != set(initializers):
            raise ValueError('Incomplete LaMa weight replacement: '
                             f'unused={sorted(inference_keys - consumed)}, '
                             f'unchanged={sorted(set(initializers) - replaced)}')
    model.producer_name = 'Censor Studio LaMa-Manga exporter'
    model.producer_version = '1'
    model.graph.name = 'lama-manga'
    model.doc_string = 'LaMa-Manga weights transplanted into the verified Carve LaMa ONNX graph.'
    onnx.helper.set_model_props(model, {
        'weights_repository': 'mayocream/lama-manga',
        'weights_revision': REVISION,
        'weights_sha256': WEIGHTS_SHA256,
        'template_sha256': TEMPLATE_SHA256,
    })
    onnx.checker.check_model(model)
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=output.parent, suffix='.onnx', delete=False) as handle:
        temporary = Path(handle.name)
    try:
        temporary.write_bytes(model.SerializeToString(deterministic=True))
        temporary.replace(output)
    finally:
        temporary.unlink(missing_ok=True)
    return output


def self_test(weights: Path, template: Path, output: Path) -> None:
    """Compare against unfused torch convolutions + torch.fft, not the template.

    The functional reference follows pinned Koharu's generator, using only the
    safe checkpoint; it deliberately does not reuse export's BN folding or FFT
    graph. A nonempty mask exercises all learned layers, not just composition.
    """
    import onnxruntime as ort
    import torch
    import torch.nn.functional as functional

    with tempfile.TemporaryDirectory(dir=output.parent) as directory:
        repeated = export(weights, template, Path(directory) / 'repeat.onnx')
        if digest(repeated) != digest(output):
            raise AssertionError('ONNX export is not byte-deterministic')
    torch.set_num_threads(2)
    with safe_open(str(weights), framework='pt', device='cpu') as checkpoint:
        state = {name: checkpoint.get_tensor(name) for name in checkpoint.keys()}

    def bn(x, prefix):
        return functional.batch_norm(x, state[prefix + '.running_mean'], state[prefix + '.running_var'],
                                     state[prefix + '.weight'], state[prefix + '.bias'], training=False, eps=1e-5)

    def conv(x, prefix, stride=1, padding=0):
        if padding:
            x = functional.pad(x, (padding,) * 4, mode='reflect')
        return functional.conv2d(x, state[prefix + '.weight'], state.get(prefix + '.bias'), stride=stride)

    def spectral(x, prefix):
        x = bn(conv(x, prefix + '.conv1.0'), prefix + '.conv1.1').relu()
        batch, channels, height, width = x.shape
        spectrum = torch.fft.rfftn(x, dim=(-2, -1), norm='ortho')
        packed = torch.stack((spectrum.real, spectrum.imag), dim=2).reshape(batch, 2 * channels, height, width // 2 + 1)
        packed = bn(conv(packed, prefix + '.fu.conv_layer'), prefix + '.fu.bn').relu()
        packed = packed.reshape(batch, channels, 2, height, width // 2 + 1)
        spectrum = torch.complex(packed[:, :, 0], packed[:, :, 1])
        transformed = torch.fft.irfftn(spectrum, s=(height, width), dim=(-2, -1), norm='ortho')
        return conv(x + transformed, prefix + '.conv2')

    def ffc(local, global_, prefix, stride=1, padding=1):
        new_local = conv(local, prefix + '.ffc.convl2l', stride, padding)
        if global_ is not None:
            new_local = new_local + conv(global_, prefix + '.ffc.convg2l', stride, padding)
        new_local = bn(new_local, prefix + '.bn_l').relu()
        new_global = None
        if prefix + '.ffc.convl2g.weight' in state:
            new_global = conv(local, prefix + '.ffc.convl2g', stride, padding)
            if global_ is not None:
                new_global = new_global + spectral(global_, prefix + '.ffc.convg2g')
            new_global = bn(new_global, prefix + '.bn_g').relu()
        return new_local, new_global

    axis = np.linspace(0, 1, 512, dtype=np.float32)
    image = np.empty((1, 3, 512, 512), dtype=np.float32)
    image[0, 0] = axis[None, :]
    image[0, 1] = axis[:, None]
    image[0, 2] = np.float32(0.5)
    mask = np.zeros((1, 1, 512, 512), dtype=np.float32)
    mask[:, :, 192:320, 224:288] = 1
    mask[:, :, :24, 64:96] = 1
    with torch.inference_mode():
        rgb, hole = torch.from_numpy(image), torch.from_numpy(mask)
        local, global_ = ffc(torch.cat((rgb * (1 - hole), hole), dim=1), None, 'model.1', padding=3)
        for index in range(2, 5):
            local, global_ = ffc(local, global_, f'model.{index}', stride=2)
        for index in range(5, 23):
            first = ffc(local, global_, f'model.{index}.conv1')
            second = ffc(*first, f'model.{index}.conv2')
            local, global_ = local + second[0], global_ + second[1]
        x = torch.cat((local, global_), dim=1)
        for index in (24, 27, 30):
            x = functional.conv_transpose2d(x, state[f'model.{index}.weight'], state[f'model.{index}.bias'],
                                           stride=2, padding=1, output_padding=1)
            x = bn(x, f'model.{index + 1}').relu()
        predicted = conv(x, 'model.34', padding=3).sigmoid()
        expected = ((predicted * hole + rgb * (1 - hole)) * 255).clamp(0, 255).numpy()
    options = ort.SessionOptions()
    options.intra_op_num_threads = 2
    options.inter_op_num_threads = 1
    session = ort.InferenceSession(str(output), sess_options=options, providers=['CPUExecutionProvider'])
    actual, = session.run(None, {'image': image, 'mask': mask})
    np.testing.assert_allclose(actual, expected, rtol=0, atol=0.03)
    np.testing.assert_array_equal(actual * (1 - mask), image * 255 * (1 - mask))
    if actual.shape != (1, 3, 512, 512) or not np.isfinite(actual).all():
        raise AssertionError('Invalid ONNX output')
    error = np.abs(actual - expected)
    print(f'LaMa-Manga torch equivalence passed: max={error.max():.8f}, mean={error.mean():.8f} RGB 0..255 units')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--weights', type=Path, required=True)
    parser.add_argument('--template', type=Path, required=True)
    parser.add_argument('--output', type=Path, default=Path(__file__).resolve().parents[1] / 'target/onnx-cache/lama-manga.onnx')
    parser.add_argument('--self-test', action='store_true')
    args = parser.parse_args()
    export(args.weights, args.template, args.output)
    if args.self_test:
        self_test(args.weights, args.template, args.output)
    print(f'{digest(args.output)}  {args.output} ({args.output.stat().st_size} bytes)')


if __name__ == '__main__':
    main()
