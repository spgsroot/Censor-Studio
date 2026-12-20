#!/usr/bin/env python3
"""Measure LaMa detail recovery on deterministic geometry; never reads dataset images."""
import argparse
import copy
import hashlib
import json
import os
from pathlib import Path
import subprocess
import tempfile
import time

import numpy as np
from PIL import Image, ImageDraw, __version__ as pillow_version


CONFIG = {
    'detection': {'enabled': False, 'use_model': False, 'device': 'cuda',
                  'mask_grow': 0, 'mask_blur': 0.0, 'adaptive_mask': False},
    'qwen': {'backend': 'lama', 'seed': 42, 'window_context': 96,
             'output_resolution': 512, 'merge_windows': False},
    'output': {'format': 'png', 'suffix': '_restored',
               'save_mask': False, 'save_overlay': False},
    'hooks': {'enabled': False, 'hooks': []},
}


def artwork(pattern, width, height):
    page = Image.new('RGB', (width, height), (244,) * 3)
    draw = ImageDraw.Draw(page)
    if pattern == 'contours':
        for inset in (16, 40, 64, 88):
            draw.ellipse((inset, inset, width - inset - 1, height - inset - 1),
                         outline=(28,) * 3, width=2)
        draw.line((0, height // 4, width - 1, height * 3 // 4), fill=(40,) * 3, width=2)
        draw.line((0, height * 3 // 4, width - 1, height // 4), fill=(40,) * 3, width=2)
    elif pattern == 'hatching':
        for x in range(-height, width, 9):
            draw.line((x, 0, x + height, height - 1), fill=(44,) * 3, width=2)
        for x in range(0, width + height, 23):
            draw.line((x, 0, x - height, height - 1), fill=(100,) * 3, width=1)
    else:
        for row, y in enumerate(range(3, height, 10)):
            for x in range(3 + 5 * (row % 2), width, 10):
                draw.ellipse((x - 2, y - 2, x + 2, y + 2), fill=(40,) * 3)
    return page


def fixtures(root):
    cases = []
    for pattern in ('contours', 'hatching', 'halftone'):
        for layout, (width, height, x, y, w, h, tile) in enumerate((
                (256, 256, 72, 80, 48, 40, 8),
                (384, 320, 192, 128, 96, 64, 12),
                (768, 192, 240, 72, 240, 40, 8),
                (192, 768, 64, 240, 48, 160, 8),
                (640, 224, 0, 76, 160, 56, 8))):
            original = artwork(pattern, width, height)
            reference = np.asarray(original)
            for kind in ('mosaic', 'black_bar', 'white_bar'):
                mh = h if kind == 'mosaic' or layout == 3 else (12 if layout == 0 else 18)
                box = (x, y, x + w, y + mh)
                source = original.copy()
                if kind == 'mosaic':
                    crop = original.crop(box)
                    crop = crop.resize(((w + tile - 1) // tile, (mh + tile - 1) // tile),
                                       Image.Resampling.BOX).resize((w, mh), Image.Resampling.NEAREST)
                    source.paste(crop, (x, y))
                else:
                    ImageDraw.Draw(source).rectangle((x, y, x + w - 1, y + mh - 1),
                                                     fill=(0 if kind == 'black_bar' else 255,) * 3)
                mask = np.zeros((height, width), dtype=bool)
                mask[y:y + mh, x:x + w] = True
                source_array = np.asarray(source)
                assert np.array_equal(source_array[~mask], reference[~mask])
                assert np.any(source_array[mask] != reference[mask])
                name = f'{pattern}_{layout}_{kind}'
                path = root / f'{name}.png'
                source.save(path)
                Image.fromarray(mask.astype(np.uint8) * 255).save(str(path) + '.censor-mask.png')
                bbox = dict(x=x, y=y, width=w, height=mh)
                sidecar = dict(version=1, id=name, path=str(path), width=width, height=height,
                               detected=True, updated_at=0,
                               regions=[dict(id=f'{name}-region', kind=kind, bbox=bbox,
                                             area=w * mh, confidence=1.0, enabled=True, settings={})])
                Path(str(path) + '.censor.json').write_text(json.dumps(sidecar), encoding='utf-8')
                cases.append(dict(name=name, pattern=pattern, kind=kind, size=[width, height],
                                  bbox=bbox, path=path, reference=reference,
                                  source=source_array, mask=mask))
    return cases


def metrics(reference, result, source, mask):
    if result.shape != reference.shape:
        raise ValueError(f'output shape {result.shape} != original {reference.shape}')
    expected = reference.astype(np.float32)
    actual = result.astype(np.float32)
    gradient_error = 0.0
    gradient_samples = 0
    true_edges = predicted_edges = matched_edges = 0
    # Both endpoints must be inside the exact mask; outside changes are scored separately.
    for axis in (0, 1):
        edges = (mask[1:, :] & mask[:-1, :]) if axis == 0 else (mask[:, 1:] & mask[:, :-1])
        predicted = np.diff(actual, axis=axis)[edges]
        truth = np.diff(expected, axis=axis)[edges]
        error = np.abs(predicted - truth)
        gradient_error += float(error.sum(dtype=np.float64))
        gradient_samples += error.size
        strong = np.mean(np.abs(truth), axis=1) >= 24
        found = np.mean(np.abs(predicted), axis=1) >= 24
        matched = strong & found & (np.mean(error, axis=1) <= 24)
        true_edges += int(strong.sum())
        predicted_edges += int(found.sum())
        matched_edges += int(matched.sum())
    outside = np.abs(result.astype(np.int16) - source.astype(np.int16))[~mask]
    return dict(mae=float(np.abs(actual - expected)[mask].mean(dtype=np.float64)),
                gradient_mae=gradient_error / max(1, gradient_samples),
                edge_precision=matched_edges / predicted_edges if predicted_edges else float(not true_edges),
                edge_recall=matched_edges / true_edges if true_edges else float(not predicted_edges),
                outside_changed_pixels=int(np.count_nonzero(np.any(outside != 0, axis=1))),
                outside_max_error=int(outside.max()))


def self_check():
    reference = np.zeros((6, 6, 3), dtype=np.uint8)
    reference[2, 2] = 100
    mask = np.zeros((6, 6), dtype=bool)
    mask[1:5, 1:5] = True
    exact = metrics(reference, reference, reference, mask)
    assert exact['mae'] == exact['gradient_mae'] == 0
    assert exact['edge_precision'] == exact['edge_recall'] == 1
    blurred = np.zeros_like(reference)
    score = metrics(reference, blurred, reference, mask)
    assert score['mae'] == 6.25 and score['gradient_mae'] > 0
    assert score['edge_recall'] == 0
    changed = reference.copy()
    changed[0, 0, 0] = 7
    score = metrics(reference, changed, reference, mask)
    assert score['mae'] == score['gradient_mae'] == 0
    assert score['outside_changed_pixels'] == 1 and score['outside_max_error'] == 7
    baseline = dict(fixture_version=2, config={}, passed=True, cases=[
        dict(name='sample', fixture_sha256='same', original_sha256='same', restored=exact)])
    candidate = copy.deepcopy(baseline)
    candidate['cases'][0]['restored']['mae'] = 0.9
    compare(candidate, baseline)
    assert candidate['passed']
    candidate['cases'][0]['restored']['mae'] = 1.1
    compare(candidate, baseline)
    assert not candidate['passed'] and candidate['regressions'][0]['metric'] == 'mae'


def evaluate(binary, root, device):
    root = root.resolve()
    root.mkdir(parents=True, exist_ok=True)
    # Retain evidence without overwriting an earlier run's fixtures or outputs.
    root = Path(tempfile.mkdtemp(prefix='run-', dir=root))
    inputs, output, settings = (root / name for name in ('input', 'output', 'config'))
    for path in (inputs, output, settings):
        path.mkdir(parents=True, exist_ok=True)
    config = copy.deepcopy(CONFIG)
    config['detection']['device'] = device
    (settings / 'config.json').write_text(json.dumps(config), encoding='utf-8')
    cases = fixtures(inputs)
    env = dict(os.environ, CENSOR_CONFIG_DIR=str(settings))
    command = [str(binary), 'inpaint', *(str(case['path']) for case in cases),
               '--backend', 'lama', '--device', device, '--seed', '42',
               '--context', '96', '--resolution', '512', '--format', 'png',
               '--output-dir', str(output), '--suffix', '_restored', '--json']
    started = time.monotonic()
    run = subprocess.run(command, cwd=root, env=env, capture_output=True,
                         text=True, encoding='utf-8', timeout=300)
    elapsed = time.monotonic() - started
    if run.returncode:
        raise RuntimeError(f'inpaint exited {run.returncode}: {run.stdout}\n{run.stderr}')
    payload = json.loads(run.stdout)
    reports = payload['reports']
    if payload['skipped'] or len(reports) != len(cases):
        raise RuntimeError('CLI did not process exactly the generated fixtures')
    by_name = {Path(report['output_path']).name: report for report in reports}
    if len(by_name) != len(cases):
        raise RuntimeError('CLI returned duplicate output paths')
    rows = []
    for case in cases:
        report = by_name[f"{case['name']}_restored.png"]
        path = Path(report['output_path']).resolve()
        if path.parent != output or report['backend'] != 'lama' or report['windows'] != 1:
            raise RuntimeError(f"unexpected output/backend/windows for {case['name']}")
        with Image.open(path) as image:
            result = np.asarray(image.convert('RGB'))
        before = metrics(case['reference'], case['source'], case['source'], case['mask'])
        after = metrics(case['reference'], result, case['source'], case['mask'])
        rows.append(dict(name=case['name'], pattern=case['pattern'], kind=case['kind'],
                         size=case['size'], bbox=case['bbox'],
                         masked_pixels=int(case['mask'].sum()),
                         fixture_sha256=hashlib.sha256(case['source'].tobytes()).hexdigest(),
                         original_sha256=hashlib.sha256(case['reference'].tobytes()).hexdigest(),
                         provider=report.get('onnx_provider'), warnings=report['warnings'],
                         retried_windows=report.get('retried_windows', 0),
                         selected_retries=report.get('selected_retries', 0),
                         texture_windows=report.get('texture_windows', 0),
                         corrupted=before, restored=after))
    summary = {}
    for group in ('all', 'contours', 'hatching', 'halftone', 'mosaic', 'black_bar', 'white_bar'):
        selected = [row for row in rows if group in ('all', row['pattern'], row['kind'])]
        summary[group] = {
            stage: {metric: sum(row[stage][metric] for row in selected) / len(selected)
                    for metric in ('mae', 'gradient_mae', 'edge_precision', 'edge_recall')}
            for stage in ('corrupted', 'restored')}
        summary[group]['cases'] = len(selected)
    passed = all((row['provider'] == device or
                  (row['provider'] is None and row['texture_windows'] == 1))
                 and not row['warnings']
                 and row['restored']['outside_changed_pixels'] == 0 for row in rows)
    return dict(schema_version=2, fixture_version=2, binary=str(binary),
                binary_sha256=hashlib.sha256(binary.read_bytes()).hexdigest(),
                numpy_version=np.__version__, pillow_version=pillow_version, config=config,
                elapsed_seconds=elapsed,
                metric_units='0..255 RGB; masked signed-gradient MAE; signed edge precision/recall at contrast >=24',
                aggregation='unweighted case means; lower errors are better; no quality threshold',
                passed=passed, summary=summary, cases=rows)


def compare(report, baseline):
    if (report['fixture_version'] != baseline['fixture_version']
            or report['config'] != baseline['config']):
        raise ValueError('baseline fixture version/config does not match')
    previous = {row['name']: row for row in baseline['cases']}
    if previous.keys() != {row['name'] for row in report['cases']}:
        raise ValueError('baseline case names do not match')
    regressions = []
    for row in report['cases']:
        old = previous[row['name']]
        for key in ('fixture_sha256', 'original_sha256'):
            if row[key] != old[key]:
                raise ValueError(f"{row['name']}: baseline {key} mismatch")
        for metric in ('mae', 'gradient_mae'):
            before, after = old['restored'][metric], row['restored'][metric]
            if after > before + max(1., before * 0.1):
                regressions.append(dict(name=row['name'], metric=metric, before=before, after=after))
    report['regressions'] = regressions
    report['passed'] &= not regressions


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--binary', default='target/release/censor.exe', type=Path)
    parser.add_argument('--device', choices=('cpu', 'cuda'), default='cuda')
    parser.add_argument('--work-dir', type=Path, default=Path('target/q2/lama/run'),
                        help='persistent synthetic fixtures and CLI output, never dataset images')
    parser.add_argument('--baseline', type=Path, help='fail on per-case MAE/gradient regressions >10% and >1')
    parser.add_argument('--json', action='store_true', help='write the complete report to stdout')
    args = parser.parse_args()
    self_check()
    report = evaluate(args.binary.resolve(strict=True), args.work_dir, args.device)
    if args.baseline:
        compare(report, json.loads(args.baseline.read_text(encoding='utf-8-sig')))
    if args.json:
        print(json.dumps(report, indent=2, allow_nan=False))
    else:
        for group, row in report['summary'].items():
            score = row['restored']
            print(f"{group}: {row['cases']} cases, MAE {score['mae']:.3f}, "
                  f"gradient MAE {score['gradient_mae']:.3f}")
        print(f"{args.device} / warnings / exact outside-mask / baseline: {'PASS' if report['passed'] else 'FAIL'}")
    raise SystemExit(0 if report['passed'] else 1)


if __name__ == '__main__':
    main()
