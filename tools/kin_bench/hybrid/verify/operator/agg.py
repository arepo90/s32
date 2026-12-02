"""Aggregate sessions jsonl: per solver mean / worst, and per-seed merged-vs-base deltas.  python3 agg.py file.jsonl"""
import json
import sys

import numpy as np

rows = [json.loads(line) for line in open(sys.argv[1]) if line.startswith('{')]
keys = ['progress', 'off', 'stuck', 'freeze_max_s', 'freezes_gt1s', 'whip', 'rot_unasked_p99', 'tr_unasked_p99',
        'j4_max_small', 'j4_fast_small', 'qdd_max', 'jerky', 'settle_motion', 'viol', 'clamps', 'hard_holds']
by = {}
for r in rows:
    by.setdefault(r['which'], {})[r['seed']] = r
for w, d in by.items():
    print(f'{w:7s} n={len(d)} ' + ' '.join(f'{k}={np.mean([r[k] for r in d.values()]):.4g}' for k in keys))
    print(f'{"":7s} worst  ' + ' '.join(
        f'{k}={(min if k == "progress" else max)(r[k] for r in d.values()):.4g}' for k in keys))
if 'merged' in by and 'base' in by:
    print('seed  prog(m/b)  stuck(m/b)  freeze_max(m/b)  whip(m/b)  j4_fast_small(m/b)')
    for s in sorted(by['merged']):
        m, b = by['merged'][s], by['base'].get(s)
        if b is None:
            continue
        print(f'{s:4d}  {m["progress"]:.3f}/{b["progress"]:.3f}  {m["stuck"]:.3f}/{b["stuck"]:.3f}  '
              f'{m["freeze_max_s"]:.2f}/{b["freeze_max_s"]:.2f}  {m["whip"]:.1f}/{b["whip"]:.1f}  '
              f'{m["j4_fast_small"]}/{b["j4_fast_small"]}')
