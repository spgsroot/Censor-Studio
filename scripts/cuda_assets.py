"""Pinned native CUDA 13 assets for portable packages (no runtime Python).

Metadata: https://pypi.org/pypi/<package>/<version>/json; DLL hashes are
from the Windows wheels' RECORD entries. GPU ORT remains usable on CPU without
CUDA or a driver. Extract companion files into the application's runtime/.
"""

import argparse
import hashlib
from pathlib import Path
import shutil
import tempfile
import zipfile

ROOT = Path(__file__).resolve().parents[1]

ORT_VERSION = '1.32.0'
GPU_WHEELS = {
    'windows-x64': (
        'https://files.pythonhosted.org/packages/ee/3b/6ce3c2548db5f8f3e639373640fa7f7fcdbcbce7b754971c0b293ab105b5/onnxruntime_gpu-1.32.0-cp312-cp312-win_amd64.whl',
        'd8bc5d7668872889d605c1e7253581e021db7dea41a142ad2ab78d6d96f3f289',
        157765830,
    ),
    'linux-x64': (
        'https://files.pythonhosted.org/packages/ce/8b/c48e90baf9b9389c4c709dae202938e03a01c7ffc792888bafcf60e9a6b6/onnxruntime_gpu-1.32.0-cp312-cp312-manylinux_2_28_x86_64.whl',
        '09637f3e38a1addc308dec5ef825a36eeb786e9615f45ec76aa29909df5cdd36',
        251396935,
    ),
}
CUDA_WHEELS = {
    'windows-x64': {
        'nvidia-cublas': (
            'https://files.pythonhosted.org/packages/52/e3/347dfb7dcea98730efb34428534452ace9350173b21db88bbe7031542ff0/nvidia_cublas-13.0.0.19-py3-none-win_amd64.whl',
            'e6ecde441aaf0bb74ed538cfb3b18aa374f452aebf0162088bcb10942f7bbc33',
            400515981,
            ('cublas64_13.dll', 'cublasLt64_13.dll'),
        ),
        'nvidia-cuda-runtime': (
            'https://files.pythonhosted.org/packages/b2/dc/43b84c49f938817626370ce2c7dbb9d6f9a3a0f9d9764e5902501e106e82/nvidia_cuda_runtime-13.0.48-py3-none-win_amd64.whl',
            '03e581c7584b13e42ce175c774f46e1219e9c574f27fe88c2ccc75dd3f926ed7',
            2926656,
            ('cudart64_13.dll',),
        ),
        'nvidia-cuda-nvrtc': (
            'https://files.pythonhosted.org/packages/4a/af/345fedb9f4c76c84ab4fa445b36bd4048a4d9db60e6bc76b4f913ff4b852/nvidia_cuda_nvrtc-13.0.88-py3-none-win_amd64.whl',
            '6bcd4e7f8e205cbe644f5a98f2f799bef9556fefc89dd786e79a16312ce49872',
            76807835,
            ('nvrtc64_130_0.dll', 'nvrtc-builtins64_130.dll'),
        ),
        'nvidia-cufft': (
            'https://files.pythonhosted.org/packages/c8/63/ce8f9aed13a9f9060acaec40769934ddc3600e3e6ad1cf407323990df7a1/nvidia_cufft-12.0.0.15-py3-none-win_amd64.whl',
            'ff2083e7c4f5bc063d37ec8399277e514ca97b554e069aa6f7eb7ce6d727dc7b',
            213342124,
            ('cufft64_12.dll',),
        ),
        'nvidia-curand': (
            'https://files.pythonhosted.org/packages/99/27/72103153b1ffc00e09fdc40ac970235343dcd1ea8bd762e84d2d73219ffa/nvidia_curand-10.4.0.35-py3-none-win_amd64.whl',
            '65b1710aa6961d326b411e314b374290904c5ddf41dc3f766ebc3f1d7d4ca69f',
            55242481,
            ('curand64_10.dll',),
        ),
        'nvidia-cudnn-cu13': (
            'https://files.pythonhosted.org/packages/78/39/21507455b1bca8b5702a9e9fc6ce73735f216f558dac2c9ede58e4d456b8/nvidia_cudnn_cu13-9.20.0.48-py3-none-win_amd64.whl',
            'af8139732b99c0118be65ea5aac97f0d46018f8c552889e49d2fb0c6261a4a24',
            350712614,
            ('cudnn64_9.dll', 'cudnn_adv64_9.dll', 'cudnn_cnn64_9.dll', 'cudnn_engines_precompiled64_9.dll', 'cudnn_engines_runtime_compiled64_9.dll', 'cudnn_graph64_9.dll', 'cudnn_heuristic64_9.dll', 'cudnn_ops64_9.dll'),
        ),
        'nvidia-nvjitlink': (
            'https://files.pythonhosted.org/packages/fb/fe/0a4a510f83ab75def397e1e3b0ea1f1b909b40765c8cf912f0506e1e6ec6/nvidia_nvjitlink-13.0.39-py3-none-win_amd64.whl',
            '478d06d3783b1c26a9bea308b972737a9fb2bb832d2254aa51fe753713b4a583',
            36034311,
            ('nvJitLink_130_0.dll',),
        ),
    },
    'linux-x64': {
        'nvidia-cublas': (
            'https://files.pythonhosted.org/packages/5a/99/210e113dde53955e97042bd76dc4ad927eca04c5b4645ec157cc59f4f3ae/nvidia_cublas-13.0.0.19-py3-none-manylinux_2_27_x86_64.whl',
            'f6723af2e8e2600a11dc384037d90d9bf93070e346c24ef2e8f9001658c99896',
            419392356,
            ('libcublas.so.13', 'libcublasLt.so.13'),
        ),
        'nvidia-cuda-runtime': (
            'https://files.pythonhosted.org/packages/cc/78/edb119083ca2ff0f09ab0cd597e97775ac3f575b8aa0caf10d68ed49e032/nvidia_cuda_runtime-13.0.48-py3-none-manylinux2014_x86_64.manylinux_2_17_x86_64.whl',
            '5b54d12087a1abff81a4cbfa6556876e3afea1fc60da2e0816da374619810c89',
            2242632,
            ('libcudart.so.13',),
        ),
        'nvidia-cuda-nvrtc': (
            'https://files.pythonhosted.org/packages/c3/68/483a78f5e8f31b08fb1bb671559968c0ca3a065ac7acabfc7cee55214fd6/nvidia_cuda_nvrtc-13.0.88-py3-none-manylinux2010_x86_64.manylinux_2_12_x86_64.whl',
            'ad9b6d2ead2435f11cbb6868809d2adeeee302e9bb94bcf0539c7a40d80e8575',
            90215200,
            ('libnvrtc.so.13', 'libnvrtc-builtins.so.13.0'),
        ),
        'nvidia-cufft': (
            'https://files.pythonhosted.org/packages/9b/9f/e298b66e584ad25bd78ad4a45b061fe7bb57a1ec011128089404ce3fcc7d/nvidia_cufft-12.0.0.15-py3-none-manylinux2014_x86_64.manylinux_2_17_x86_64.whl',
            '9f160b1f018e80bcb0d7c0fa50564b042fa26b13edc1b1ff14b6375a9edd2812',
            214085489,
            ('libcufft.so.12',),
        ),
        'nvidia-curand': (
            'https://files.pythonhosted.org/packages/a5/9f/be0a41ca4a4917abf5cb9ae0daff1a6060cc5de950aec0396de9f3b52bc5/nvidia_curand-10.4.0.35-py3-none-manylinux_2_27_x86_64.whl',
            '1aee33a5da6e1db083fe2b90082def8915f30f3248d5896bcec36a579d941bfc',
            59544258,
            ('libcurand.so.10',),
        ),
        'nvidia-cudnn-cu13': (
            'https://files.pythonhosted.org/packages/6e/5e/edb9c0ae051602c3ccaffe424256463636d639e27d7f302dde9975ef9e7a/nvidia_cudnn_cu13-9.20.0.48-py3-none-manylinux_2_27_x86_64.whl',
            '0c45dd8eeb50b603f07995b1b300c62ffe6a1980482b82b3bcf94a4ca9d49304',
            366173588,
            ('libcudnn.so.9', 'libcudnn_adv.so.9', 'libcudnn_cnn.so.9', 'libcudnn_engines_precompiled.so.9', 'libcudnn_engines_runtime_compiled.so.9', 'libcudnn_graph.so.9', 'libcudnn_heuristic.so.9', 'libcudnn_ops.so.9'),
        ),
        'nvidia-nvjitlink': (
            'https://files.pythonhosted.org/packages/95/39/726edebeb76f3efc25c79f885429fa1227c9d200e20ea219bf724b382e19/nvidia_nvjitlink-13.0.39-py3-none-manylinux2010_x86_64.manylinux_2_12_x86_64.whl',
            'bc3179be558329ef9687884c6faa27cdc0659bdbc642432ec8cc6cc00d182627',
            40709605,
            ('libnvJitLink.so.13',),
        ),
    },
}
# Official Windows wheel RECORD hashes also authenticate an offline loose cache.
WINDOWS_DLLS = {
    'cublas64_13.dll': (
        '5d083083cdd613577496791dd96d00fe3a78c955684b53ca46a8ffa3e0b1e170', 50288240),
    'cublasLt64_13.dll': (
        'e1c26671801ecd435baf97c6e9cfe28196cf55005c2039356b48030b09ce5dd5', 477896816),
    'cudart64_13.dll': (
        '58c509047f9dd1879cf82c6d5375a95c02c7bd295ae6c8362c745c936e2afc31', 470640),
    'nvrtc-builtins64_130.dll': (
        'cd4ce3e0351b0d10f43b07c667782028420e03858999fab65207c40a28546d19', 4471328),
    'nvrtc64_130_0.dll': (
        '28d1021a82003f4aed742ea36ece1d595e32a107f915dfbd07d3ee8764858bce', 90965024),
    'cufft64_12.dll': (
        '611ba7e40dfab64b9b5bd35f4ad3593e00a8e93785fbf53160d9398aacd5ac14', 284331040),
    'curand64_10.dll': (
        'da51792dc1b4768ea8207a21f5a2e05226263ae399b310cfd9bc7efb481b5530', 58863672),
    'cudnn64_9.dll': (
        '9933c8f1897930e91c75c5789ff3883dd74437f9b430214b4db37e5b00f18305', 273008),
    'cudnn_adv64_9.dll': (
        '7a106e9ba24fe1bb80250d598052ad8de1cf1c83fb4e8b0709a58eafd5530373', 106935920),
    'cudnn_cnn64_9.dll': (
        '664133a39b4f4e87b313aca220157041e52b3af707d8b35b57bce43b3e76476c', 1528432),
    'cudnn_engines_precompiled64_9.dll': (
        '7f4bac7dee1490395dfac0c115598b2e5936a44936890ffa37f8d2e7772f096e', 206805616),
    'cudnn_engines_runtime_compiled64_9.dll': (
        '4f64015c5c277a7b49ead956bb791fa805d194584f894507fb385acfda5667ef', 24853104),
    'cudnn_graph64_9.dll': (
        '4304205b99e3bbf0e9ff7356bd7b1414639025bd3256ba3f715f729cb4c606fe', 2376304),
    'cudnn_heuristic64_9.dll': (
        'c77916ce651e6322638deceb55450b04801fb94a612960229affcc21c48c6418', 58922096),
    'cudnn_ops64_9.dll': (
        '849a00faebd533ddac2e3bbe328b888b9f302327dcd66876b812a230a72bec5f', 36692592),
    'nvJitLink_130_0.dll': (
        'b6c247de22ee23ef60d0148bd3a3343164891cd9f2e9946bf23fc459d12c5222', 88218656),
}


GPU_LIBRARIES = {
    'windows-x64': {
        'onnxruntime.dll': 'onnxruntime.dll',
        'onnxruntime_providers_shared.dll': 'onnxruntime_providers_shared.dll',
        'onnxruntime_providers_cuda.dll': 'onnxruntime_providers_cuda.dll',
    },
    'linux-x64': {
        'libonnxruntime.so.1.32.0': 'libonnxruntime.so',
        'libonnxruntime_providers_shared.so': 'libonnxruntime_providers_shared.so',
        'libonnxruntime_providers_cuda.so': 'libonnxruntime_providers_cuda.so',
    },
}


def _unpack(wheel, directory, members):
    files = {}
    with zipfile.ZipFile(wheel) as archive:
        for member, name in members.items():
            path = directory / name
            path.parent.mkdir(parents=True, exist_ok=True)
            # Exact paths only; atomic replacement never writes through a cache hardlink.
            with tempfile.TemporaryDirectory(dir=path.parent) as tmp:
                pending = Path(tmp) / 'asset'
                with archive.open(member) as source, pending.open('wb') as dest:
                    shutil.copyfileobj(source, dest)
                pending.replace(path)
            files[name] = path
    return files


def _verify_loose(path, sha256, size):
    if path.is_symlink() or path.parent.is_symlink() or not path.is_file():
        raise SystemExit(f'Expected a regular CUDA cache file: {path.name}')
    if path.stat().st_size != size:
        raise SystemExit(f'SHA-256/size mismatch in CUDA cache: {path.name}')
    with path.open('rb') as source:
        if hashlib.file_digest(source, 'sha256').hexdigest() != sha256:
            raise SystemExit(f'SHA-256/size mismatch in CUDA cache: {path.name}')


def gpu_files(target, cache, fetch):
    """Base GPU-enabled ORT, without CUDA dependencies or unused TensorRT/Python."""
    if target not in GPU_WHEELS:
        raise SystemExit(f'Unsupported CUDA platform: {target}')
    cache = Path(cache)
    url, sha256, size = GPU_WHEELS[target]
    wheel = fetch(url, cache / url.rsplit('/', 1)[1], sha256, size)
    members = {f'onnxruntime/capi/{src}': f'runtime/{dest}'
               for src, dest in GPU_LIBRARIES[target].items()}
    members.update({f'onnxruntime/{name}': f'licenses/onnxruntime/{name}'
                    for name in ('LICENSE', 'ThirdPartyNotices.txt')})
    return _unpack(wheel, cache / f'onnxruntime-gpu-{ORT_VERSION}-{target}', members)


def _cuda_members(target, package, libraries):
    component = 'cudnn' if package == 'nvidia-cudnn-cu13' else 'cu13'
    folder = ('bin' if component == 'cudnn' else 'bin/x86_64') if target == 'windows-x64' else 'lib'
    return {f'nvidia/{component}/{folder}/{name}': f'runtime/{name}' for name in libraries}


def cuda_files(target, cache, fetch):
    """App-local CUDA dependencies, independently packageable from GPU ORT.

    Windows can avoid downloads with verified loose DLLs in
    <cache>/cuda-windows-x64/runtime/. Symlinks and mismatched files are rejected.
    Otherwise fetch is the same integrity-checking callback as onnx_assets.fetch.
    """
    if target not in CUDA_WHEELS:
        raise SystemExit(f'Unsupported CUDA platform: {target}')
    cache = Path(cache)
    extracted = cache / f'cuda-{target}'
    files = {}
    for package, (url, sha256, size, libraries) in CUDA_WHEELS[target].items():
        members = _cuda_members(target, package, libraries)
        missing = {}
        for member, name in members.items():
            path = extracted / name
            if target == 'windows-x64' and (path.exists() or path.is_symlink()):
                _verify_loose(path, *WINDOWS_DLLS[path.name])
                files[name] = path
            else:
                missing[member] = name
        if missing:
            wheel = fetch(url, cache / url.rsplit('/', 1)[1], sha256, size)
            files.update(_unpack(wheel, extracted, missing))
    for name in ('NVIDIA-CUDA.txt', 'NVIDIA-cuDNN-LICENSE.txt', 'CUDA-NOTICE.txt'):
        files[f'licenses/{name}'] = ROOT / 'licenses' / name
    return files


def self_test():
    """Offline cache-integrity and archive-allowlist regression checks."""
    with tempfile.TemporaryDirectory() as tmp:
        directory = Path(tmp)
        wheel = directory / 'fixture.whl'
        with zipfile.ZipFile(wheel, 'w') as archive:
            archive.writestr('allowed.dll', b'native library')
            archive.writestr('../../private.onnx', b'never publish')
        files = _unpack(wheel, directory / 'output', {'allowed.dll': 'runtime/allowed.dll'})
        assert set(files) == {'runtime/allowed.dll'}
        assert files['runtime/allowed.dll'].read_bytes() == b'native library'
        assert not (directory / 'private.onnx').exists()
        path = files['runtime/allowed.dll']
        sha256 = hashlib.sha256(path.read_bytes()).hexdigest()
        _verify_loose(path, sha256, path.stat().st_size)
        path.write_bytes(b'changed library')
        try:
            _verify_loose(path, sha256, path.stat().st_size)
        except SystemExit:
            pass
        else:
            raise AssertionError('Modified loose cache was accepted')
        path.unlink()
        path.mkdir()
        try:
            _verify_loose(path, sha256, 0)
        except SystemExit:
            pass
        else:
            raise AssertionError('Non-file loose cache was accepted')
    windows = {name for data in CUDA_WHEELS['windows-x64'].values() for name in data[3]}
    assert windows == set(WINDOWS_DLLS)
    assert {'cublas64_13.dll', 'cublasLt64_13.dll'} <= windows
    assert {'nvrtc64_130_0.dll', 'nvrtc-builtins64_130.dll', 'nvJitLink_130_0.dll'} <= windows
    for target, packages in CUDA_WHEELS.items():
        for package, (url, sha256, size, libraries) in packages.items():
            assert url.startswith('https://files.pythonhosted.org/') and len(sha256) == 64 and size > 0
            assert all(name.startswith('runtime/') for name in _cuda_members(target, package, libraries).values())
    print('CUDA assets self-check passed (integrity, allowlist, native-only split).')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--self-test', action='store_true', required=True)
    parser.parse_args()
    self_test()
