"""Tuning helper: python3 cands/baselines/tune.py <solver> '<json list of param dicts>' [nsweep]"""
import sys, json, os, numpy as np
sys.path.insert(0, 'bench')
from kin import ArmKin
import run, scenarios
kin = ArmKin()
SCS = scenarios.build(kin)

def score(r):
    return (min(r['progress'], 1.0) - 1.5 * r['off'] - 0.5 * r['stuck'] - 0.01 * r['jerky']
            - 1.0 * (r['vel_viol'] > 0) - 5 * (r['lim_viol'] > 0) - 5 * r['nan'])

def evaluate(mod, params, nsweep=40, quiet=False):
    rows = {}
    for n, sc in SCS.items():
        rows[n] = run.run_scenario(mod, kin, sc, params)
    rng = np.random.default_rng(5)
    sw = []
    for i in range(nsweep):
        q0 = rng.uniform(kin.lower + 0.05, kin.upper - 0.05)
        sc = dict(q0=q0, segs=scenarios.random_segs(10_000 + 5 * 1000 + i, 4.0, 1.0))
        sw.append(run.run_scenario(mod, kin, sc, params))
    s_sc = np.mean([score(r) for r in rows.values()])
    s_sw = np.mean([score(r) for r in sw]) if sw else 0
    if not quiet:
        print(f'{json.dumps(params)}')
        for n, r in rows.items():
            print(f'  {n:22s} P={r["progress"]:.3f} off={r["off"]:.3f} st={r["stuck"]:.3f} qd={r["qd_pk"]:.2f} vv={r["vel_viol"]} qdd={r["qdd_pk"]:.1f} jk={r["jerky"]} lv={r["lim_viol"]} dr={r["drift"]:.4f} segs=' +
                  ' '.join(f'{s["progress"]:.2f}/{s["off"]:.2f}' for s in r['segments'] if s['progress'] is not None)[:200])
        if sw:
            print(f'  SWEEP P={np.mean([e["progress"] for e in sw]):.3f} p10={np.percentile([e["progress"] for e in sw],10):.3f} off={np.mean([e["off"] for e in sw]):.3f} offp90={np.percentile([e["off"] for e in sw],90):.3f} stuck={np.mean([e["stuck"] for e in sw]):.3f} vv={sum(e["vel_viol"]>0 for e in sw)} lv={sum(e["lim_viol"]>0 for e in sw)} jk={sum(e["jerky"] for e in sw)}')
    print(f'  SCORE scen={s_sc:.4f} sweep={s_sw:.4f} total={s_sc + s_sw:.4f}', flush=True)
    return s_sc, s_sw

if __name__ == '__main__':
    mod = run.load_solver(sys.argv[1])
    plist = json.loads(sys.argv[2]) if len(sys.argv) > 2 else [{}]
    ns = int(sys.argv[3]) if len(sys.argv) > 3 else 40
    quiet = len(plist) > 3
    for p in plist:
        if quiet: print(json.dumps(p), end=' ')
        evaluate(mod, p, ns, quiet)
