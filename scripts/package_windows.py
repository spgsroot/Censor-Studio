"""Build a local portable Windows x64 ZIP from release outputs and redistributables.

Includes pinned ONNX Runtime, CUDA and LaMa Manga. A populated --onnx-cache
works offline. --fetch-runtime also fetches the native diffusion library.
Requires Python 3.11+. Detector weights are never
auto-discovered: --local-detector creates a private -local archive, not for CI.
"""
from argparse import ArgumentParser
from pathlib import Path
import ctypes
import os
import shutil
import subprocess
import sys
import tarfile
import tempfile
import zipfile

from onnx_assets import add_arguments, asset_files, digest, fetch, smoke_test

ROOT = Path(__file__).resolve().parents[1]
NAME = 'Censor-Studio-win64'
CRT = ('vcruntime140.dll', 'vcruntime140_1.dll', 'msvcp140.dll', 'msvcp140_codecvt_ids.dll')


def fetch_runtime(directory, cache):
    # Only open verified archives; copy the exact DLLs, never archive paths.
    sd = cache / 'diffusion-master-1236-da52b0f-win64.tar.gz'
    fetch('https://github.com/koharu-rs/diffusion/releases/download/'
             'master-1236-da52b0f/x86_64-pc-windows-msvc-cuda.tar.gz', sd,
             'f21034da6bcbc0fce73058a1b7a719ad6ec4fbceee213cec5cafb2dead5f4e09')
    with tarfile.open(sd, 'r:gz') as archive:
        with archive.extractfile('./stable-diffusion.dll') as src, (directory / 'stable-diffusion.dll').open('xb') as dst:
            shutil.copyfileobj(src, dst)


def default_crt():
    vs = Path(os.environ['ProgramFiles']) / 'Microsoft Visual Studio'
    paths = sorted(vs.glob('*/*/VC/Redist/MSVC/*/x64/Microsoft.VC*.CRT/vcruntime140.dll'))
    return paths[-1].parent if paths else None


def main():
    if os.name != 'nt' or ctypes.sizeof(ctypes.c_void_p) != 8:
        raise SystemExit('Build this distribution on Windows x64 using 64-bit Python.')
    koharu = Path(os.environ['LOCALAPPDATA']) / 'koharu'
    parser = ArgumentParser(description=__doc__)
    add_arguments(parser)
    parser.add_argument('--crt', type=Path, default=default_crt())
    parser.add_argument('--bin-dir', type=Path, default=ROOT / 'target/release')
    parser.add_argument('--fetch-runtime', action='store_true', help='Fetch verified diffusion instead of using a local DLL')
    parser.add_argument('--diffusion', type=Path, default=koharu / 'store/diffusion/master-1236-da52b0f/x86_64-pc-windows-msvc-cuda')
    args = parser.parse_args()
    if not args.crt:
        parser.error('Specify --crt pointing to the x64 Microsoft.VC*.CRT redistributable folder')
    if args.fetch_runtime:
        with tempfile.TemporaryDirectory() as work:
            args.diffusion = Path(work)
            fetch_runtime(args.diffusion, args.onnx_cache)
            package(args)
    else:
        package(args)


def package(args):
    onnx = asset_files('windows-x64', args.onnx_cache, args.local_detector)
    files = {
        'censor-studio.exe': args.bin_dir / 'censor-studio.exe',
        'censor.exe': args.bin_dir / 'censor.exe',
        'skills/censor-studio/SKILL.md': ROOT / 'skills/censor-studio/SKILL.md',
        'README.md': ROOT / 'README.md',
        'README.ru.md': ROOT / 'README.ru.md',
        'docs/artifact-qa.md': ROOT / 'docs/artifact-qa.md',
        **{'docs/images/' + name: ROOT / 'docs/images' / name for name in (
            '1.png', 'overlay.png', 'result.png', 'qa-shift.png',
            'overlay-en.png', 'result-en.png', 'overlay-ru.png', 'result-ru.png',
        )},
        **{name: ROOT / name for name in ('LICENSE-MOSAIC-DETECTOR', 'LICENSE-MIT', 'LICENSE-APACHE')},
        **{'licenses/' + name: ROOT / 'licenses' / name for name in (
            'NOTICE.txt', 'Koharu-MIT.txt', 'tch-MIT.txt', 'NVIDIA-CUDA.txt',
            'stable-diffusion-MIT.txt', 'ggml-MIT.txt',
        )},
        'START.txt': ROOT / 'docs/portable-windows.txt',
        'runtime/stable-diffusion.dll': args.diffusion / 'stable-diffusion.dll',
        **{name: args.crt / name for name in CRT},
        **onnx,
    }
    for path in files.values():
        if not path.is_file():
            raise SystemExit(f'Missing file: {path}')
    dest = ROOT / 'target/portable'
    dest.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=dest) as tmp:
        archive = Path(tmp) / (NAME + ('-local' if args.local_detector else '') + '.zip')
        with zipfile.ZipFile(archive, 'w', compression=zipfile.ZIP_DEFLATED, compresslevel=1) as out:
            for name, path in files.items():
                out.write(path, NAME + '/' + name)
        if archive.stat().st_size >= 2**31:
            raise SystemExit('ZIP exceeds the GitHub release asset limit (2 GiB)')
        with zipfile.ZipFile(archive) as check:
            check.extractall(tmp)  # CRC and actual layout check
        extracted = Path(tmp) / NAME
        # Load in a fresh process, with no CUDA paths or Koharu search. Windows
        # releases all DLL handles before the temporary files are removed.
        subprocess.run([sys.executable, '-I', '-c', '''
import ctypes, os
with os.add_dll_directory(os.getcwd()):
    lib = ctypes.WinDLL(os.path.abspath('runtime/stable-diffusion.dll'), winmode=0xD00)
    for symbol in ('sd_ctx_create', 'sd_generate_image', 'sd_ctx_free'):
        getattr(lib, symbol)
    ort = ctypes.WinDLL(os.path.abspath('runtime/onnxruntime.dll'), winmode=0xD00)
    getattr(ort, 'OrtGetApiBase')
'''], cwd=extracted, check=True)
        smoke_test(extracted)
        # Never replace the output directory wholesale: it may contain user models.
        for name in files:
            target = dest / archive.stem / name
            target.parent.mkdir(parents=True, exist_ok=True)
            (extracted / name).replace(target)
        target = dest / archive.name
        checksum = digest(archive)
        archive.replace(target)
        target.with_suffix('.zip.sha256').write_text(f'{checksum}  {target.name}\n', encoding='ascii', newline='\n')
        print(f'{target} ({target.stat().st_size / 1e6:.1f} MB) SHA-256: {checksum}')


if __name__ == '__main__':
    main()
