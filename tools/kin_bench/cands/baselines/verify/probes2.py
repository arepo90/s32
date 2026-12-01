"""Extra probes: permanent-stuck after long boundary push, determinism, exact-singular edge inputs, dt=0.02 on visible set."""
import sys
import numpy as np
sys.path.insert(0, 'bench'); sys.path.insert(0, 'cands/baselines/verify')
from kin import ArmKin
import run, scenarios
from probes import evaluate, V, W, READY, _segs, X, Y, Z, O
kin = ArmKin(); mod = run.load_solver(sys.argv[1]); np.set_printoptions(precision=3, suppress=True)
# 1. long push then very long inward
r, Q = evaluate(mod, kin, dict(q0=READY, segs=_segs((10, V * X, O), (15, -V * X, O), (1, O, O))))
print('push10_in15', f"prog={r['prog']:.3f} off={r['off']:.3f} segs={r['segs']} qf={r['qf']}")
i = 1000
for t in [1000, 1100, 1300, 1600, 2000, 2500]: print('   t=%.1fs q=' % (t / 100), Q[t])
# 2. determinism
a = evaluate(mod, kin, scenarios.build(kin)['random_joystick'])[1]; b = evaluate(mod, kin, scenarios.build(kin)['random_joystick'])[1]
print('deterministic:', np.array_equal(a, b))
# 3. exact-singular edge inputs, single steps
s = mod.make_solver(kin, 0.01)
cases = {'q0_zero_twist': (np.zeros(6), np.zeros(6)), 'q0_lost_axis': (np.zeros(6), None), 'stretch_radial': (np.array(READY[:2] + [2.9727] + READY[3:]), 'rad'),
         'q0_tiny_1e-12': (np.zeros(6), np.full(6, 1e-12)), 'q0_huge_100': (np.zeros(6), np.full(6, 100.0)), 'at_all_limits_out': (kin.upper.copy(), np.array([.15, .15, .15, .5, .5, .5]))}
for n, (q, tw) in cases.items():
    if tw is None:
        z = kin.frames(q)[1]; tw = np.r_[0, 0, 0, 0.5 * np.cross(z[3], z[4]) / np.linalg.norm(np.cross(z[3], z[4]))]
    if isinstance(tw, str):
        c = kin.wrist_center(q); tw = np.r_[0.15 * c / np.linalg.norm(c), 0, 0, 0]
    s.reset(q.copy()); outs = []
    with np.errstate(all='raise'):
        try:
            qq = q.copy()
            for k in range(5): qq = np.asarray(s.step(qq.copy(), tw.copy()), float); outs.append(qq)
            print(n, 'ok finite=', np.all(np.isfinite(qq)), 'maxstep(rad/s)=%.3f' % (np.max(np.abs(np.diff(np.array([q] + outs), axis=0))) / 0.01),
                  'inlim=', bool(np.all(qq >= kin.lower - 1e-9) and np.all(qq <= kin.upper + 1e-9)))
        except Exception as e:
            print(n, 'EXCEPTION under np.errstate(raise):', type(e).__name__, e)
# 4. dt = 0.02 on all visible scenarios (own evaluator)
for n, sc in scenarios.build(kin).items():
    r1, _ = evaluate(mod, kin, sc, 0.01); r2, _ = evaluate(mod, kin, sc, 0.02)
    print(f"dt02 {n:22s} dt.01 prog={r1['prog']:.3f} off={r1['off']:.3f} | dt.02 prog={r2['prog']:.3f} off={r2['off']:.3f} "
          f"velv={r2['velv']} qdd={r2['qdd_pk']:.1f} jerky={r2['jerky']} lim={r2['lim']} drift={r2['drift']:.4f} nan={r2['nan']}")
