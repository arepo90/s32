"""Quick wrist-track probes (subset of hybrid/gates.py) with per-case detail.
usage: python3 probe.py <solver.py> [params-json] [which: fine,boot,chatter,lost,all]"""
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, os.path.join(ROOT, 'hybrid'))
sys.path.insert(0, os.path.join(ROOT, 'bench'))
import gates  # noqa: E402
from gates import episode, metrics, V, WR, X, Y, Z, O  # noqa: E402


def main():
    path = sys.argv[1]
    params = json.loads(sys.argv[2]) if len(sys.argv) > 2 else {}
    which = sys.argv[3] if len(sys.argv) > 3 else 'all'
    kin = gates.ArmKin()
    mod = gates.load(path)
    if which in ('fine', 'all'):
        q0 = np.array([0.0, -1.7, 0.969, 0.0, 0.02, 0.0])
        for s in (0.01, 0.03, 0.10):
            for nm, (v, w) in zip(('ty', 'rz', 'rx', '-tz'),
                                  ((s * V * Y, O), (O, s * WR * Z), (O, s * WR * X), (-s * V * Z, O))):
                Q, C = episode(mod, kin, q0, [(1.5, v, w)], params)
                m = metrics(kin, Q, C)
                dq = np.abs(np.diff(Q, axis=0)).max(axis=0) / 0.01
                print(f'fine {s:4.2f} {nm:3s} prog {m["progress"]:.3f} off {m["off"]:.3f} whip {m["whip"]:7.2f} '
                      f'qdpk {np.round(dq, 3)} q4end {Q[-1][3]:+.3f}')
    if which in ('boot', 'all'):
        Q, C = episode(mod, kin, np.zeros(6), [(2.0, O, WR * Z)], params)
        tr = float(np.linalg.norm(kin.fk(Q[-1])[:3, 3] - kin.fk(Q[0])[:3, 3]))
        m = metrics(kin, Q, C)
        mx = max(float(np.linalg.norm(kin.fk(q)[:3, 3] - kin.fk(Q[0])[:3, 3])) for q in Q)
        print(f'boot_yaw trans {tr:.4f} (max {mx:.4f}) prog {m["progress"]:.3f} off {m["off"]:.3f} qend {np.round(Q[-1], 3)}')
    if which in ('chatter', 'lost', 'all'):
        import scenarios
        import run as bench_run
        alt = gates._alt(os.path.join(ROOT, 'holdout', 'holdout_scenarios.py'))
        scs = dict(scenarios.build(kin))
        scs.update(alt.build(kin))
        names = ['chatter_wrist'] if which == 'chatter' else ['chatter_wrist', 'wrist_lost_dir', 'wrist_lost_dir_exact',
                                                              'slow_fine', 'wrist_cross', 'boot_zero']
        for n in names:
            r = bench_run.run_scenario(mod, kin, scs[n], params)
            print(f'{n:22s} prog {r["progress"]:.3f} off {r["off"]:.3f} stuck {r["stuck"]:.3f} '
                  f'viol {r["lim_viol"] + r["vel_viol"]}')


if __name__ == '__main__':
    main()
