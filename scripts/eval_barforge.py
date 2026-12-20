#!/usr/bin/env python3
"""Compare detectors on local BarForge pairs (numpy, Pillow). Never generates images.

python scripts/eval_barforge.py DATASET --baseline OLD_CLI --binary NEW_CLI --model model.onnx
Use --groups groups.json for a {"file.png": "work/page group"} source split.
Without provenance the split is by unique original, not an independent work holdout.
"""
import argparse
from collections import Counter
from hashlib import sha256
import json
import os
from pathlib import Path
import shutil
import subprocess
import tempfile

import numpy as np
from PIL import Image


def rgb(path):
    with Image.open(path) as image:
        return np.asarray(image.convert('RGB'))


def inventory(root, groups):
    names = sorted(p.name for p in (root / 'clean').glob('*.png'))
    if not names or names != sorted(p.name for p in (root / 'censored').glob('*.png')):
        raise ValueError('Expected corresponding clean/ and censored/ PNG files')
    seen, pairs, split = {}, [], {}
    for name in names:
        original = rgb(root / 'clean' / name)
        painted = rgb(root / 'censored' / name)
        if original.shape != painted.shape:
            raise ValueError(f'{name}: mismatched dimensions')
        digest = sha256(str(original.shape).encode())
        digest.update(original)
        source = digest.hexdigest()
        group = groups[name] if groups is not None else source
        if split.setdefault(source, group) != group:
            raise ValueError(f'{name}: a repeated source crosses groups')
        digest.update(painted)
        key = digest.hexdigest()
        changed = np.any(original != painted, axis=2)
        colors = painted[changed]
        exact = bool(colors.size and not colors.any())
        pairs.append(dict(name=name, digest=key, duplicate=seen.get(key), exact_black=exact,
                          split='holdout' if int(sha256(group.encode()).hexdigest(), 16) % 4 == 0 else 'dev',
                          changed=int(changed.sum()), fraction=float(changed.mean()),
                          caption=(root / 'clean' / Path(name).with_suffix('.txt')).is_file()))
        seen.setdefault(key, name)
    return pairs


def summarize(rows):
    tp, fp, fn = (sum(r[key] for r in rows) for key in ('tp', 'fp', 'fn'))
    return dict(pairs=len(rows), tp=tp, fp=fp, fn=fn, recall=tp / max(1, tp + fn),
                precision=tp / max(1, tp + fp), iou=tp / max(1, tp + fp + fn),
                misses=sum(r['tp'] == 0 for r in rows))


def evaluate(root, pairs, binary, model=None):
    rows = {}
    with tempfile.TemporaryDirectory() as work:
        tmp = Path(work)
        inputs = tmp / 'inputs'
        inputs.mkdir()
        for p in pairs:
            if p['duplicate']:
                continue
            for kind in ('clean', 'censored'):
                shutil.copyfile(root / kind / p['name'], inputs / (kind + '_' + p['name']))
        (tmp / 'config.json').write_text(json.dumps({'hooks': {'enabled': False},
                                                   'output': {'save_mask': True, 'save_overlay': False}}))
        env = {k: v for k, v in os.environ.items() if not k.startswith('CENSOR_')}
        env.update(CENSOR_CONFIG_DIR=work, LOCALAPPDATA=work, APPDATA=work, HOME=work, USERPROFILE=work)
        flags = ['--model', str(model.resolve(strict=True)), '--use-model'] if model else ['--no-model']
        result = subprocess.run([binary.resolve(strict=True), 'detect', inputs, '--json', *flags],
                                cwd=tmp, env=env, capture_output=True, encoding='utf-8', timeout=300)
        if result.returncode:
            raise RuntimeError(result.stderr)
        report = json.loads(result.stdout)
        detected = {Path(r['path']).name: r for r in report['detected']}
        if report['skipped'] or len(detected) != 2 * sum(not p['duplicate'] for p in pairs):
            raise ValueError('Incomplete detector run')
        for p in pairs:
            name = p['name']
            if p['duplicate']:
                rows[name] = rows[p['duplicate']]
                continue
            row = rows[name] = {}
            for kind in ('clean', 'censored'):
                item = detected[kind + '_' + name]
                if model and item['warnings']:
                    raise RuntimeError(f"{name}: {item['warnings']}")
                with Image.open(item['mask_path']) as image:
                    mask = np.asarray(image) > 0
                row[kind] = dict(pixels=int(mask.sum()), classes=Counter(r['kind'] for r in item['regions']))
                if kind == 'censored' and p['exact_black']:
                    truth = np.any(rgb(inputs / ('clean_' + name)) != rgb(inputs / ('censored_' + name)), axis=2)
                    hit = int((mask & truth).sum())
                    row.update(tp=hit, fp=int(mask.sum()) - hit, fn=p['changed'] - hit)
    unique = [p for p in pairs if not p['duplicate']]
    exact = [p for p in unique if p['exact_black']]
    summary = {s: summarize([rows[p['name']] for p in exact if s in ('all', p['split'])])
               for s in ('all', 'dev', 'holdout')}
    summary['including_duplicates'] = summarize([rows[p['name']] for p in pairs if p['exact_black']])
    for name, items in [('clean', unique), ('clean_including_duplicates', pairs)]:
        counts = [rows[p['name']]['clean']['pixels'] for p in items]
        summary[name] = dict(files=len(items), positive=sum(bool(n) for n in counts), pixels=sum(counts))
    return dict(summary=summary, rows=rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('dataset', type=Path)
    parser.add_argument('--binary', type=Path, default=Path('target/release/censor.exe'))
    parser.add_argument('--baseline', type=Path)
    parser.add_argument('--model', type=Path)
    parser.add_argument('--groups', type=Path)
    args = parser.parse_args()
    groups = json.loads(args.groups.read_text(encoding='utf-8')) if args.groups else None
    pairs = inventory(args.dataset, groups)
    runs = {}
    for version, binary in [('baseline', args.baseline), ('current', args.binary)]:
        if binary:
            runs[version] = evaluate(args.dataset, pairs, binary)
            if args.model:
                runs[version + '_model'] = evaluate(args.dataset, pairs, binary, args.model)
    print(json.dumps(dict(split_by='group' if groups else 'original', pairs=pairs, runs=runs), indent=2))


if __name__ == '__main__':
    main()
