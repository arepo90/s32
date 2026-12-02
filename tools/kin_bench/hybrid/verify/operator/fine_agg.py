"""Compare fine_merged.jsonl vs fine_base.jsonl (same poses/dirs).  python3 fine_agg.py"""
import json
from collections import defaultdict

import numpy as np

D = '/tmp/claude-1000/-home-arepo-s32/e67861f7-55a2-448d-9e4c-5f4692bfac35/scratchpad/hybrid/verify_operator/'
M = {(r['pose'], r['s'], r['dir']): r for r in map(json.loads, open(D + 'fine_merged.jsonl'))}
B = {(r['pose'], r['s'], r['dir']): r for r in map(json.loads, open(D + 'fine_base.jsonl'))}
keys = sorted(set(M) & set(B))
print(f'{len(keys)} paired episodes')
for s in (0.01, 0.03, 0.10, 0.30):
    ks = [k for k in keys if k[1] == s]
    for tag, X in (('merged', M), ('base', B)):
        p = np.array([X[k]['progress'] for k in ks])
        w = np.array([X[k]['whip'] for k in ks])
        o = np.array([X[k]['off'] for k in ks])
        print(f's={s:.2f} {tag:6s} prog mean {p.mean():.3f} p5 {np.percentile(p, 5):.3f} min {p.min():.3f} | '
              f'<0.5: {np.sum(p < 0.5):3d}  whip p95 {np.percentile(w, 95):6.1f} max {w.max():7.1f} >15: {np.sum(w > 15):3d} '
              f'| off mean {o.mean():.3f}')
# worst regressions merged vs base
reg = sorted(keys, key=lambda k: M[k]['progress'] - B[k]['progress'])
print('\nworst progress regressions (merged - base):')
for k in reg[:25]:
    m, b = M[k], B[k]
    print(f'pose {k[0]:2d} s={k[1]:.2f} {k[2]:3s} prog {m["progress"]:.3f}/{b["progress"]:.3f} whip {m["whip"]:.1f}/{b["whip"]:.1f} '
          f'off {m["off"]:.3f}/{b["off"]:.3f} q0={m["q0"]} smin={m["smin"]}')
print('\nmerged whip > 15:')
for k in sorted(keys, key=lambda k: -M[k]['whip'])[:15]:
    m, b = M[k], B[k]
    if m['whip'] <= 15:
        break
    print(f'pose {k[0]:2d} s={k[1]:.2f} {k[2]:3s} whip {m["whip"]:.1f}/{b["whip"]:.1f} prog {m["progress"]:.3f}/{b["progress"]:.3f} '
          f'wrist_travel {m["wrist_travel"]:.3f} q0={m["q0"]}')
# per-pose stuck episodes (progress < 0.1) count
cnt = defaultdict(lambda: [0, 0])
for k in keys:
    cnt[k[0]][0] += M[k]['progress'] < 0.1
    cnt[k[0]][1] += B[k]['progress'] < 0.1
print('\nepisodes with progress < 0.1, merged / base:', sum(v[0] for v in cnt.values()), '/', sum(v[1] for v in cnt.values()))
print('per pose (merged/base) where differ:', {p: v for p, v in cnt.items() if v[0] != v[1]})
pr = [M[k]['post_release'] for k in keys]
print('post-release drift max merged %.5f base %.5f' % (max(pr), max(B[k]['post_release'] for k in keys)))
print('clamps merged', sum(M[k]['clamps'] for k in keys), 'base', sum(B[k]['clamps'] for k in keys))
