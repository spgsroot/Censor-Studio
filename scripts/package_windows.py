"""Build a local portable Windows x64 ZIP from release outputs and redistributables.

Run on the packager's machine. Offline by default; --fetch-runtime downloads
only the pinned runtime archives, never model weights. Requires Python 3.11+.
Check the distribution terms for your source builds before publishing externally.
"""
from argparse import ArgumentParser
from pathlib import Path
import ctypes
import hashlib
import os
import shutil
import subprocess
import sys
import tarfile
import tempfile
import zipfile

ROOT = Path(__file__).resolve().parents[1]
NAME = 'Censor-Studio-win64'
CRT = ('vcruntime140.dll', 'vcruntime140_1.dll', 'msvcp140.dll', 'msvcp140_codecvt_ids.dll')
CUDA = ('cublas64_13.dll', 'cublasLt64_13.dll')


def digest(path):
    with path.open('rb') as src:
        return hashlib.file_digest(src, 'sha256').hexdigest()


def download(url, path, sha256):
    subprocess.run(['curl.exe', '-fsSL', '--proto', '=https', '--retry', '3',
                    '--max-time', '900', '-o', str(path), url], check=True)
    if digest(path) != sha256:
        raise SystemExit(f'SHA-256 mismatch: {url}')


def fetch_runtime(directory):
    # Only open verified archives; copy the exact DLLs, never archive paths.
    sd = directory / 'diffusion.tar.gz'
    download('https://github.com/koharu-rs/diffusion/releases/download/'
             'master-1236-da52b0f/x86_64-pc-windows-msvc-cuda.tar.gz', sd,
             'f21034da6bcbc0fce73058a1b7a719ad6ec4fbceee213cec5cafb2dead5f4e09')
    with tarfile.open(sd, 'r:gz') as archive:
        with archive.extractfile('./stable-diffusion.dll') as src, (directory / 'stable-diffusion.dll').open('xb') as dst:
            shutil.copyfileobj(src, dst)
    wheel = directory / 'cublas.whl'
    download('https://files.pythonhosted.org/packages/52/e3/347dfb7dcea98730efb34428534452ace9350173b21db88bbe7031542ff0/'
             'nvidia_cublas-13.0.0.19-py3-none-win_amd64.whl', wheel,
             'e6ecde441aaf0bb74ed538cfb3b18aa374f452aebf0162088bcb10942f7bbc33')
    with zipfile.ZipFile(wheel) as archive:
        for name in CUDA:
            with archive.open('nvidia/cu13/bin/x86_64/' + name) as src, (directory / name).open('xb') as dst:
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
    parser.add_argument('--crt', type=Path, default=default_crt())
    parser.add_argument('--bin-dir', type=Path, default=ROOT / 'target/release')
    parser.add_argument('--fetch-runtime', action='store_true', help='Fetch verified diffusion and cuBLAS instead of using local DLLs')
    parser.add_argument('--diffusion', type=Path, default=koharu / 'store/diffusion/master-1236-da52b0f/x86_64-pc-windows-msvc-cuda')
    parser.add_argument('--cuda', type=Path, default=koharu / 'packages/cuda/nvidia-cublas--13.0.0.19/nvidia/cu13/bin/x86_64')
    args = parser.parse_args()
    if not args.crt:
        parser.error('Specify --crt pointing to the x64 Microsoft.VC*.CRT redistributable folder')
    if args.fetch_runtime:
        with tempfile.TemporaryDirectory() as work:
            args.diffusion = args.cuda = Path(work)
            fetch_runtime(args.diffusion)
            package(args)
    else:
        package(args)


def package(args):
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
        **{'runtime/' + name: args.cuda / name for name in CUDA},
    }
    for path in files.values():
        if not path.is_file():
            parser.error(f'Missing file: {path}')
    dest = ROOT / 'target/portable'
    dest.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=dest) as tmp:
        archive = Path(tmp) / (NAME + '.zip')
        with zipfile.ZipFile(archive, 'w', compression=zipfile.ZIP_DEFLATED, compresslevel=1) as out:
            for name, path in files.items():
                out.write(path, NAME + '/' + name)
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
'''], cwd=extracted, check=True)
        # Never replace the output directory wholesale: it may contain user models.
        for name in files:
            target = dest / NAME / name
            target.parent.mkdir(parents=True, exist_ok=True)
            (extracted / name).replace(target)
        target = dest / archive.name
        checksum = digest(archive)
        archive.replace(target)
        target.with_suffix('.zip.sha256').write_text(f'{checksum}  {target.name}\n', encoding='ascii', newline='\n')
        print(f'{target} ({target.stat().st_size / 1e6:.1f} MB) SHA-256: {checksum}')


if __name__ == '__main__':
    main()
