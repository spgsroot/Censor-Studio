#!/usr/bin/env python3
"""Exercise small and mixed-pitch grids with the release CLI, without external images."""
import argparse
import json
from pathlib import Path
import random
import subprocess
import tempfile

from eval_detect import iou


def make_page(path, width, height, grids):
    """Draw (left, top, cell width/height, columns, rows) on an off-white PPM."""
    pixels = bytearray([244]) * (3 * width * height)
    expected = []
    for x, y, dx, dy, nx, ny in grids:
        w, h = dx * nx, dy * ny
        assert x + w <= width and y + h <= height
        expected.append(dict(x=x, y=y, width=w, height=h))
        for ty in range(ny):
            row = b''.join(bytes([205 if (tx + ty) % 2 else 125]) * (3 * dx) for tx in range(nx))
            for yy in range(y + ty * dy, y + (ty + 1) * dy):
                start = (yy * width + x) * 3
                pixels[start:start + len(row)] = row
    path.write_bytes(f'P6\n{width} {height}\n255\n'.encode() + pixels)
    return expected


def jpeg_fixtures(root):
    """Optional stress test: independently shaded cells, mixed pitches and JPEG loss."""
    from PIL import Image, ImageDraw

    rng = random.Random(921)
    pages = {}
    for i in range(12):
        page = Image.new('RGB', (981, 339), (244,) * 3)
        draw = ImageDraw.Draw(page)
        name = f'jpeg_{i}.jpg'
        pages[name] = []
        sizes = (8, 16, 24) if i % 2 == 0 else (12, 20, 8)
        for j, step in enumerate(sizes):
            left, top = 41 + 320 * j, 45
            for y in range(top, top + 240, step):
                for x in range(left, left + 240, step):
                    draw.rectangle((x, y, x + step - 1, y + step - 1), fill=(rng.randrange(115, 236),) * 3)
            pages[name].append(dict(x=left, y=top, width=240, height=240))
        page.save(root / name, quality=88)
    return pages


def fixtures(root):
    pages = {}
    sizes = [(s, s) for s in (8, 9, 10, 11, 12, 16, 19, 20, 24, 32)] + [(16, 20), (20, 16)]
    for dx, dy in sizes:
        for layout, nx, ny in [('normal', 16, 14), ('wide', 34, 5), ('tall', 5, 34)]:
            name = f'{layout}_{dx}_{dy}.ppm'
            grid = (49, 73, dx, dy, min(nx, 560 // dx), min(ny, 536 // dy))
            pages[name] = make_page(root / name, 641, 641, [grid])
    for i, pitches in enumerate([(8, 16, 24), (24, 8, 16), (12, 20, 8)]):
        name = f'mixed_{i}.ppm'
        grids = [(41 + j * 320, 45, s, s, 240 // s, 240 // s) for j, s in enumerate(pitches)]
        pages[name] = make_page(root / name, 981, 339, grids)
    return pages


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--binary', default='target/release/censor.exe')
    parser.add_argument('--jpeg', action='store_true', help='include random JPEG grids (requires Pillow)')
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument('--fixed', action='store_true', help='disable adaptive padding')
    mode.add_argument('--legacy', action='store_true', help='compare with an older CLI without --adaptive-mask')
    args = parser.parse_args()
    with tempfile.TemporaryDirectory(prefix='mosaic_eval_') as directory:
        root = Path(directory)
        pages = fixtures(root)
        groups = ['single', 'mixed']
        if args.jpeg:
            pages.update(jpeg_fixtures(root))
            groups.append('jpeg')
        cmd = [args.binary, 'detect', directory, '--no-model', '--json', '--grow', '12', '--blur', '4',
               '--min-area', '48', '--merge-gap', '6']
        if not args.legacy:
            cmd += ['--adaptive-mask', 'false' if args.fixed else 'true']
        result = subprocess.run(cmd, check=True, capture_output=True, text=True, encoding='utf-8')
        report = {Path(m['path']).name: m['regions'] for m in json.loads(result.stdout)['detected']}
        if pages.keys() != report.keys():
            raise SystemExit('Detector did not return exactly the generated pages')
        failed = False
        for group in groups:
            scores = []
            unmatched = 0
            for name, boxes in pages.items():
                prefix = name.split('_')[0]
                if (prefix if prefix in ('mixed', 'jpeg') else 'single') != group:
                    continue
                predictions = list(report[name])
                for box in boxes:
                    best, index = max(((iou(box, r['bbox']), j) for j, r in enumerate(predictions)
                                       if r['kind'] == 'mosaic'), default=(0.0, None))
                    scores.append(best)
                    if best >= 0.5:
                        predictions.pop(index)
                    else:
                        print(f'{name} {box}: IoU {best:.3f}')
                unmatched += len(predictions)
            matched = sum(s >= 0.5 for s in scores)
            print(f'{group}: {matched}/{len(scores)}, mean best IoU {sum(scores)/len(scores):.3f}, '
                  f'unmatched predictions {unmatched}')
            failed |= matched != len(scores) or unmatched > 0
        raise SystemExit(int(failed))


if __name__ == '__main__':
    main()
