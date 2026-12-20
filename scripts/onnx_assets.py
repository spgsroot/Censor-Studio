"""Pinned ONNX assets for portable packages; no Python is needed at runtime.

Prepare the same layout without building: python scripts/onnx_assets.py
A populated --onnx-cache works offline. --local-detector is explicit, local-only.
"""

import argparse
import hashlib
import json
import os
from pathlib import Path
import platform
import shutil
import subprocess
import tempfile
import urllib.request
import zipfile

import cuda_assets

ROOT = Path(__file__).resolve().parents[1]
CACHE = ROOT / 'target/onnx-cache'
MAC_ORT_VERSION = '1.23.2'
WHEELS = {
    'macos-arm64': (
        'https://files.pythonhosted.org/packages/1b/9e/f748cd64161213adeef83d0cb16cb8ace1e62fa501033acdd9f9341fff57/onnxruntime-1.23.2-cp312-cp312-macosx_13_0_arm64.whl',
        'b8f029a6b98d3cf5be564d52802bb50a8489ab73409fa9db0bf583eabb7c2321',
        17195929,
        {'libonnxruntime.1.23.2.dylib': 'libonnxruntime.dylib'},
    ),
}
MANGA_SHA256 = 'b0de147699a8df6b760499e2eaee40bd5cabf48ea418c227df08edc47bc82852'


def digest(path):
    with path.open('rb') as source:
        return hashlib.file_digest(source, 'sha256').hexdigest()


def fetch(url, path, sha256, size=None):
    """Verify even cached downloads, before opening any archive; publish atomically."""
    def verify(candidate):
        if (size is not None and candidate.stat().st_size != size) or digest(candidate) != sha256:
            raise SystemExit(f'SHA-256/size mismatch: {candidate}; remove the invalid cache file to retry')

    if path.exists():
        verify(path)
        return path
    if not url.startswith('https://'):
        raise ValueError('Asset downloads require HTTPS')
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=path.parent) as tmp:
        pending = Path(tmp) / 'download'
        print(f'Downloading {url}', flush=True)
        with urllib.request.urlopen(url, timeout=120) as source, pending.open('wb') as target:
            if not source.url.startswith('https://'):
                raise ValueError('Asset download redirected away from HTTPS')
            shutil.copyfileobj(source, target)
        verify(pending)
        pending.replace(path)
    return path


def host_target():
    host = platform.system(), platform.machine().lower()
    targets = {('Windows', 'amd64'): 'windows-x64', ('Windows', 'x86_64'): 'windows-x64',
               ('Linux', 'x86_64'): 'linux-x64', ('Darwin', 'arm64'): 'macos-arm64'}
    if host not in targets:
        raise SystemExit(f'Unsupported ONNX platform: {host}')
    return targets[host]


def add_arguments(parser):
    parser.add_argument('--onnx-cache', type=Path, default=CACHE,
                        help='Verified asset cache; a populated cache needs no network')
    parser.add_argument('--local-detector', type=Path,
                        help='Explicit local-only detector ONNX; forbidden in CI and never fetched')


def detector_files(path):
    if path is None:
        return {}
    if os.environ.get('CI') or os.environ.get('GITHUB_ACTIONS'):
        raise SystemExit('--local-detector is forbidden in CI/public releases')
    if path.is_symlink() or not path.is_file() or path.stat().st_size == 0:
        raise SystemExit(f'Expected a nonempty local detector ONNX file: {path}')
    return {'models/eromanga-seg/model.onnx': path}


def manga_model(cache):
    model = cache / 'lama-manga.onnx'
    if not model.exists():
        from export_lama_manga import REVISION, TEMPLATE_SHA256, WEIGHTS_SHA256, export

        weights = fetch(f'https://huggingface.co/mayocream/lama-manga/resolve/{REVISION}/lama-manga.safetensors',
                        cache / 'lama-manga.safetensors', WEIGHTS_SHA256, 204332996)
        template = fetch('https://huggingface.co/Carve/LaMa-ONNX/resolve/'
                         'c3c0c9e468934d62e79c329e35d82dd09ff8c444/lama_fp32.onnx',
                         cache / 'lama_fp32.onnx', TEMPLATE_SHA256, 208044816)
        with tempfile.TemporaryDirectory(dir=cache) as tmp:
            pending = export(weights, template, Path(tmp) / model.name)
            if digest(pending) != MANGA_SHA256:
                raise SystemExit('Unexpected LaMa Manga export; check the pinned build dependencies')
            pending.replace(model)
    elif digest(model) != MANGA_SHA256:
        raise SystemExit(f'LaMa Manga checksum mismatch: remove {model} and rebuild')
    return model


def runtime_files(target, cache):
    if target in cuda_assets.GPU_WHEELS:
        return {**cuda_assets.gpu_files(target, cache, fetch),
                **cuda_assets.cuda_files(target, cache, fetch)}
    url, sha256, size, libraries = WHEELS[target]
    wheel = fetch(url, cache / url.rsplit('/', 1)[1], sha256, size)
    extracted = cache / f'onnxruntime-{MAC_ORT_VERSION}-{target}'
    files = {}
    with zipfile.ZipFile(wheel) as archive:
        members = {f'onnxruntime/capi/{src}': f'runtime/{dst}' for src, dst in libraries.items()}
        members.update({f'onnxruntime/{name}': f'licenses/onnxruntime/{name}'
                        for name in ('LICENSE', 'ThirdPartyNotices.txt')})
        for member, name in members.items():
            path = extracted / name
            path.parent.mkdir(parents=True, exist_ok=True)
            # Exact members and destinations only: no archive path extraction.
            with archive.open(member) as source, path.open('wb') as dest:
                shutil.copyfileobj(source, dest)
            files[name] = path
    return files


def asset_files(target, cache=CACHE, local_detector=None):
    """Return an explicit allowlist, never glob local models into a public package."""
    files = detector_files(local_detector)
    files.update(runtime_files(target, cache))
    files['models/lama-manga.onnx'] = manga_model(cache)
    files['licenses/LaMa-Manga-MIT.txt'] = ROOT / 'licenses/LaMa-Manga-MIT.txt'
    files['licenses/LaMa-Apache-2.0.txt'] = ROOT / 'LICENSE-APACHE'
    files['licenses/ONNX-NOTICE.txt'] = ROOT / 'licenses/ONNX-NOTICE.txt'
    return files


def prepare(output, target, cache=CACHE, local_detector=None):
    files = asset_files(target, cache, local_detector)
    for name, source in files.items():
        dest = output / name
        dest.parent.mkdir(parents=True, exist_ok=True)
        # Avoid rewriting a large cached model already prepared for local checks.
        if dest.is_file() and dest.stat().st_size == source.stat().st_size and digest(dest) == digest(source):
            continue
        with tempfile.TemporaryDirectory(dir=dest.parent) as tmp:
            pending = Path(tmp) / 'asset'
            shutil.copyfile(source, pending)
            pending.replace(dest)
    return files


def smoke_test(directory):
    """Run the extracted app with fresh settings; a DLL load alone is not inference."""
    from eval_mosaic import make_page

    cli = directory.resolve() / ('censor.exe' if os.name == 'nt' else 'censor')
    detector = directory / 'models/eromanga-seg/model.onnx'
    with tempfile.TemporaryDirectory(prefix='Первый запуск ') as work:
        page = Path(work) / 'сетка 1.ppm'
        make_page(page, 384, 320, [(112, 80, 16, 16, 10, 10)])
        env = {k: v for k, v in os.environ.items() if not k.startswith('CENSOR_')}
        # Exercise first-run defaults, not --no-model or the packager's Koharu cache.
        env.update(dict.fromkeys(('CENSOR_CONFIG_DIR', 'LOCALAPPDATA', 'APPDATA', 'USERPROFILE',
                                  'HOME', 'XDG_DATA_HOME', 'XDG_CONFIG_HOME'), work))

        def run(*args):
            data = subprocess.check_output([cli, *args, '--json'], cwd=work, env=env, timeout=180)
            return json.loads(data)

        status = run('status')
        if status['backend'] != 'lama' or not status['onnx_runtime'] or not status['lama_model']:
            raise SystemExit('Clean profile did not find the bundled LaMa Manga backend')
        if detector.is_file():
            if not status['model_path'] or not Path(status['model_path']).samefile(detector):
                raise SystemExit('Packaged detector was not selected')
        elif status['model_path'] is not None:
            raise SystemExit(f"Unexpected detector in clean profile: {status['model_path']}")
        detected = run('detect', page)['detected'][0]
        if detected['warnings'] or not any(r['kind'] == 'mosaic' for r in detected['regions']):
            raise SystemExit(f'Packaged detection failed: {detected}')
        result = run('inpaint', page)['reports'][0]
        if result['backend'] != 'lama' or result['warnings'] or not Path(result['output_path']).is_file():
            raise SystemExit(f'Packaged LaMa failed: {result}')
        if result['onnx_provider'] not in ('cpu', 'cuda', 'coreml'):
            raise SystemExit(f"Unknown LaMa Manga provider: {result['onnx_provider']}")
        print(f"Portable detection + LaMa Manga ({result['onnx_provider']}) passed: {result['duration_ms']} ms Inpaint")


def self_test():
    """Small offline regression check: cache integrity and local detector isolation."""
    from unittest.mock import patch

    with tempfile.TemporaryDirectory() as tmp:
        cache = Path(tmp) / 'lama-manga.onnx'
        cache.write_bytes(b'neutral synthetic asset')
        checksum = digest(cache)
        with patch('urllib.request.urlopen', side_effect=AssertionError('unexpected network')):
            assert fetch('https://invalid.example/asset', cache, checksum, cache.stat().st_size) == cache
            try:
                fetch('https://invalid.example/asset', cache, '0' * 64)
            except SystemExit:
                pass
            else:
                raise AssertionError('Corrupt cache was accepted')
        assert detector_files(None) == {}
        with patch.dict(os.environ, {'CI': 'true'}):
            try:
                detector_files(cache)
            except SystemExit:
                pass
            else:
                raise AssertionError('CI accepted a private detector')
        with patch.dict(os.environ, {}, clear=True):
            assert detector_files(cache) == {'models/eromanga-seg/model.onnx': cache}
        wheel = Path(tmp) / 'fixture.whl'
        with zipfile.ZipFile(wheel, 'w') as archive:
            for name in ('capi/runtime.dll', 'LICENSE', 'ThirdPartyNotices.txt'):
                archive.writestr('onnxruntime/' + name, b'neutral synthetic fixture')
            archive.writestr('../../escaped.txt', b'not extracted')
            archive.writestr('models/eromanga-seg/model.onnx', b'not bundled')
        spec = ('https://invalid.example/fixture.whl', digest(wheel), wheel.stat().st_size,
                {'runtime.dll': 'runtime.dll'})
        with patch.dict(WHEELS, {'fixture': spec}), patch('urllib.request.urlopen', side_effect=AssertionError('unexpected network')):
            with patch.dict(globals(), MANGA_SHA256=checksum):
                files = asset_files('fixture', Path(tmp))
                cache.write_bytes(b'wrong weights')
                try:
                    manga_model(Path(tmp))
                except SystemExit:
                    pass
                else:
                    raise AssertionError('Modified LaMa Manga graph was accepted')
        assert files['runtime/runtime.dll'].read_bytes() == b'neutral synthetic fixture'
        assert 'models/eromanga-seg/model.onnx' not in files
        assert not (Path(tmp) / 'escaped.txt').exists()
    cuda_assets.self_test()
    print('ONNX asset self-check passed (offline cache, integrity, archive allowlist, private detector guard).')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    add_arguments(parser)
    parser.add_argument('--output', type=Path, default=ROOT / 'target/onnx')
    parser.add_argument('--target', choices=[*WHEELS, *cuda_assets.GPU_WHEELS])
    parser.add_argument('--self-test', action='store_true')
    args = parser.parse_args()
    if args.self_test:
        self_test()
        return
    prepare(args.output, args.target or host_target(), args.onnx_cache, args.local_detector)
    print(f'ONNX Runtime and LaMa Manga ready: {args.output}')


if __name__ == '__main__':
    main()
