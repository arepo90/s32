"""Wrist-track trade-off probe: fine (whip/prog per case), slow_fine (per segment), chatter, lost_dir, boot_yaw.
usage: python3 fs.py <solver.py> '<json params>' [...more param sets]"""
import json, os, sys, warnings
warnings.filterwarnings('ignore')
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, os.path.join(ROOT, 'hybrid')); sys.path.insert(0, os.path.join(ROOT, 'bench'))
import gates, scenarios, run as bench_run
from gates import episode, metrics, V, WR, X, Y, Z, O
kin = gates.ArmKin(); mod = gates.load(sys.argv[1])
alt = gates._alt(os.path.join(ROOT, 'holdout', 'holdout_scenarios.py'))
scs = dict(scenarios.build(kin)); scs.update(alt.build(kin))
which = os.environ.get('FS', 'fine,sf,ch,lost,boot').split(',')
for ps in sys.argv[2:]:
    p = json.loads(ps); out = [ps]
    if 'fine' in which:
        q0 = np.array([0.0, -1.7, 0.969, 0.0, 0.02, 0.0]); W_, P_ = [], []
        for s in (0.01, 0.03, 0.10):
            for v, w in ((s * V * Y, O), (O, s * WR * Z), (O, s * WR * X), (-s * V * Z, O)):
                Q, C = episode(mod, kin, q0, [(1.5, v, w)], p); m = metrics(kin, Q, C)
                W_.append(m['whip']); P_.append(m['progress'])
        out.append('fine whip ' + ' '.join(f'{x:.0f}' for x in W_) + f' | max {max(W_):.1f}')
        out.append('fine prog ' + ' '.join(f'{x:.2f}' for x in P_) + f' | min {min(P_):.3f}')
    if 'sf' in which:
        sc = scs['slow_fine']; Q, C = episode(mod, kin, sc['q0'], sc['segs'], p)
        seg = [metrics(kin, Q, C, slice(150 * i, 150 * i + 150)) for i in range(4)]
        r = bench_run.run_scenario(mod, kin, sc, p)
        out.append(f"slow_fine {r['progress']:.3f} segs " + ' '.join(f"{m['progress']:.2f}/w{m['whip']:.0f}" for m in seg))
    for nm, key in (('chatter_wrist', 'ch'), ('wrist_lost_dir', 'lost'), ('wrist_lost_dir_exact', 'lost'), ('stretch_wrist_combo', 'lost')):
        if key in which:
            r = bench_run.run_scenario(mod, kin, scs[nm], p); out.append(f"{nm} {r['progress']:.3f}/{r['off']:.3f}")
    if 'boot' in which:
        Q, C = episode(mod, kin, np.zeros(6), [(2.0, O, WR * Z)], p)
        out.append(f"boot_yaw tr {np.linalg.norm(kin.fk(Q[-1])[:3,3]-kin.fk(Q[0])[:3,3]):.4f} prog {metrics(kin,Q,C)['progress']:.3f}")
    print('\n  '.join(out), flush=True)
