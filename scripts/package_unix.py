"""Package native Linux x64 or macOS arm64 release binaries with Python 3.11.4+."""

import argparse
import hashlib
import io
import os
from pathlib import Path
import platform
import subprocess
import sys
import tarfile
import tempfile

from onnx_assets import add_arguments, asset_files, smoke_test


ROOT = Path(__file__).resolve().parents[1]
NAME = 'Censor-Studio'
BINARIES = ('censor', 'censor-studio')
TARGETS = {
    ('Linux', 'x86_64'): 'linux-x64',
    ('Darwin', 'arm64'): 'macos-arm64',
}
# Keep the public file list explicit, as in package_windows.py.
DOCUMENTS = (
    'README.md', 'README.ru.md', 'skills/censor-studio/SKILL.md',
    'docs/artifact-qa.md', 'LICENSE-MOSAIC-DETECTOR', 'LICENSE-MIT', 'LICENSE-APACHE',
    'licenses/NOTICE.txt', 'licenses/Koharu-MIT.txt', 'licenses/tch-MIT.txt',
    'licenses/NVIDIA-CUDA.txt', 'licenses/stable-diffusion-MIT.txt', 'licenses/ggml-MIT.txt',
    'docs/images/1.png', 'docs/images/overlay.png', 'docs/images/result.png',
    'docs/images/qa-shift.png', 'docs/images/overlay-en.png', 'docs/images/result-en.png',
    'docs/images/overlay-ru.png', 'docs/images/result-ru.png',
)
START = b'''Censor Studio - Linux x64 or macOS arm64 (use the matching archive)

Extract the entire archive and open a terminal in Censor-Studio.
  ./censor --version       Check the CLI
  ./censor status --json   Inspect local resources
  ./censor-studio           Launch the GUI in a desktop session

Linux: built on Ubuntu 24.04 with X11 and Wayland. If libxkbcommon-x11.so.0
is missing, install libxkbcommon-x11-0 on Ubuntu. File dialogs use a desktop portal.
macOS: Apple Silicon binaries, not a notarized app bundle.

LaMa Manga runs offline. Auto tries NVIDIA CUDA on Linux x64 and Core ML
on Apple Silicon, falling back to CPU. Use inpaint --device cpu to opt out.
Detector model weights are not included in public packages; use Media for
heuristic detection or configure a local detector. See licenses/ONNX-NOTICE.txt.
Windows runtime instructions in the READMEs do not apply here.
'''


def build_archive(archive, bin_dir, onnx):
    files = {name: (bin_dir if name in BINARIES else ROOT) / name for name in BINARIES + DOCUMENTS}
    files.update(onnx)
    with tarfile.open(archive, 'w:gz', compresslevel=1) as out:
        for name, path in files.items():
            binary = name in BINARIES
            if path.is_symlink() or not path.is_file():
                raise SystemExit(f'Expected a regular file: {path}')
            if binary and not os.access(path, os.X_OK):
                raise SystemExit(f'Not executable: {path}')
            # Fresh headers omit local owner names and never encode links.
            member = tarfile.TarInfo(f'{NAME}/{name}')
            member.mode = 0o755 if binary else 0o644
            member.size = path.stat().st_size
            with path.open('rb') as source:
                out.addfile(member, source)
        member = tarfile.TarInfo(f'{NAME}/START.txt')
        member.size = len(START)
        out.addfile(member, io.BytesIO(START))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    add_arguments(parser)
    parser.add_argument('--bin-dir', type=Path, default=ROOT / 'target/release')
    args = parser.parse_args()
    host = platform.system(), platform.machine().lower()
    if host not in TARGETS:
        parser.error(f'Unsupported host: {host[0]} {host[1]}; expected Linux x64 or macOS arm64')

    onnx = asset_files(TARGETS[host], args.onnx_cache, args.local_detector)
    dest = ROOT / 'target/portable'
    dest.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=dest) as tmp:
        suffix = '-local' if args.local_detector else ''
        archive = Path(tmp) / f'{NAME}-{TARGETS[host]}{suffix}.tar.gz'
        build_archive(archive, args.bin_dir, onnx)
        if archive.stat().st_size >= 2**31:
            raise SystemExit('Archive exceeds the GitHub release asset limit (2 GiB)')
        with tarfile.open(archive, 'r:gz') as check:
            check.extractall(tmp, filter='data')
        extracted = Path(tmp) / NAME
        for name in BINARIES:
            path = extracted / name
            if not path.is_file() or not os.access(path, os.X_OK):
                raise SystemExit(f'Missing or non-executable archive binary: {name}')
        subprocess.run(['./censor', '--version'], cwd=extracted, check=True)
        subprocess.run([sys.executable, '-I', '-c', '''
import ctypes, os, sys
name = 'libonnxruntime.dylib' if sys.platform == 'darwin' else 'libonnxruntime.so'
library = ctypes.CDLL(os.path.abspath('runtime/' + name))
getattr(library, 'OrtGetApiBase')
'''], cwd=extracted, check=True)

        smoke_test(extracted)
        with archive.open('rb') as source:
            digest = hashlib.file_digest(source, 'sha256').hexdigest()
        checksum = archive.with_name(archive.name + '.sha256')
        checksum.write_text(f'{digest}  {archive.name}\n', encoding='ascii', newline='\n')
        archive.replace(dest / archive.name)
        checksum.replace(dest / checksum.name)
        print(f'{dest / archive.name} SHA-256: {digest}')


if __name__ == '__main__':
    main()
