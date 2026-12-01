"""Clean-stop check on the legitimately blocked cases (strict label BLOCKED_* and spec label
BLOCKED_*, progress < 0.15 for the given result file).
Per case, 1 s of ramped command, measured from FK like the bench:
  off_path   off-direction EE path length / commanded length (same as 'off')
  wander     |net EE displacement| / EE path length  (1 = straight, ~0 = dithering in place)
  rev        joint-velocity sign reversals (|qd| > 0.02 rad/s on both sides), summed over joints
  qdd_pk     peak joint acceleration (rad/s^2)
  tail_v     mean |qd|_inf over the last 0.3 s (does it come to rest?)
usage: python3 jitter.py res.json solver.py [solver2.py ...]
"""
import json
import os
import sys

import numpy as np

S = '/tmp/claude-1000/-home-arepo--claude-spares-spare-FgABJP/e67861f7-55a2-448d-9e4c-5f4692bfac35/scratchpad'
sys.path.insert(0, os.path.join(S, 'bench'))
sys.path.insert(0, os.path.join(S, 'trap', 'nlp_pose'))
from kin import ArmKin, rot_log  # noqa
import run as br  # noqa
import trace as T  # noqa

WT = np.diag([1, 1, 1, .25, .25, .25])


def one(mod, kin, c):
    s = mod.make_solver(kin, 0.01)
    q = np.array(c['q0'], float)
    s.reset(q.copy())
    Rw = kin.R_world_base
    tgt = np.concatenate([Rw.T @ np.array(c['v_world']), Rw.T @ np.array(c['w_world'])])
    cmd = np.zeros(6)
    qds, xs = [], []
    cl = of = 0.0
    for k in range(100):
        cmd = np.concatenate([br.ramp(cmd[:3], tgt[:3], 1.5), br.ramp(cmd[3:], tgt[3:], 5.0)])
        qn = np.asarray(s.step(q.copy(), cmd.copy()), float)
        Ta, Tb = kin.fk(q), kin.fk(qn)
        x = WT @ np.concatenate([Tb[:3, 3] - Ta[:3, 3], rot_log(Tb[:3, :3] @ Ta[:3, :3].T)])
        wc = WT @ cmd * 0.01
        nc = np.linalg.norm(wc)
        ch = wc / nc
        cl += nc
        of += np.linalg.norm(x - (x @ ch) * ch)
        xs.append(x)
        qds.append((qn - q) / 0.01)
        q = qn
    qd = np.array(qds)
    xs = np.array(xs)
    big = np.abs(qd) > 0.02
    rev = int(np.sum((np.sign(qd[1:]) != np.sign(qd[:-1])) & big[1:] & big[:-1]))
    qdd = np.abs(np.diff(qd, axis=0)).max() / 0.01
    path = np.linalg.norm(xs, axis=1).sum()
    wander = np.linalg.norm(xs.sum(0)) / max(path, 1e-12)
    return dict(off=of / cl, wander=wander, rev=rev, qdd=qdd, tail_v=float(np.abs(qd[-30:]).max(1).mean()),
                path=path / cl)


def main():
    R = json.load(open(sys.argv[1]))['results']
    ids = [r['id'] for r in R if r['progress'] < 0.15 and
           (r['label'].startswith('BLOCKED') or r['label_strict'].startswith('BLOCKED'))]
    kin = ArmKin()
    for sp in sys.argv[2:]:
        mod = br.load_solver(sp)
        rows = []
        for cid in ids:
            c = T.load_case(cid)
            d = one(mod, kin, c)
            d['id'] = cid
            rows.append(d)
        A = {k: np.array([r[k] for r in rows]) for k in ('off', 'wander', 'rev', 'qdd', 'tail_v', 'path')}
        print(f'{sp}: n={len(rows)}  off mean {A["off"].mean():.3f} p90 {np.percentile(A["off"], 90):.3f} max {A["off"].max():.3f} | '
              f'path mean {A["path"].mean():.3f} | reversals mean {A["rev"].mean():.2f} max {A["rev"].max()} (cases>3: {(A["rev"] > 3).sum()}) | '
              f'qdd_pk p90 {np.percentile(A["qdd"], 90):.1f} max {A["qdd"].max():.1f} | tail |qd| mean {A["tail_v"].mean():.4f} max {A["tail_v"].max():.3f}')
        for r in sorted(rows, key=lambda r: -(r['rev'] + 10 * r['off']))[:8]:
            print('   ', {k: (round(v, 3) if isinstance(v, float) else v) for k, v in r.items()})
        json.dump(rows, open(os.path.join(S, 'trap/nlp_pose', 'jitter_' + os.path.basename(os.path.dirname(sp)) + '_' + os.path.basename(sp) + '.json'), 'w'))


if __name__ == '__main__':
    main()
