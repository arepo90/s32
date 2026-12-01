"""Parallel evaluation of param sets on visible scenarios (+ optional mini sweep).
python3 cands/qp_dik/tune.py solver.py '[{...}, {...}]' [--sweep N]"""
import sys, os, json, argparse
import numpy as np
from multiprocessing import Pool
ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..'))
sys.path.insert(0, os.path.join(ROOT, 'bench'))
import run, scenarios
from kin import ArmKin

def job(args):
    solver, params, kind, key = args
    kin = ArmKin(); mod = run.load_solver(solver)
    if kind == 'sc':
        sc = scenarios.build(kin)[key]
    else:
        rng = np.random.default_rng(5)
        q0s = [rng.uniform(kin.lower + 0.05, kin.upper - 0.05) for _ in range(key + 1)]
        sc = dict(q0=q0s[key], segs=scenarios.random_segs(10_000 + 5 * 1000 + key, 4.0, 1.0))
    r = run.run_scenario(mod, kin, sc, params)
    return {k: r[k] for k in ('progress', 'off', 'stuck', 'drift', 'qd_pk', 'vel_viol', 'qdd_pk', 'jerky', 'lim_viol', 'nan', 'ms_p99')}

if __name__ == '__main__':
    ap = argparse.ArgumentParser(); ap.add_argument('solver'); ap.add_argument('psets')
    ap.add_argument('--sweep', type=int, default=0); ap.add_argument('--procs', type=int, default=8)
    a = ap.parse_args()
    psets = json.loads(a.psets)
    kin = ArmKin(); names = list(scenarios.build(kin).keys())
    jobs = []
    for pi, p in enumerate(psets):
        jobs += [(a.solver, p, 'sc', n) for n in names]
        jobs += [(a.solver, p, 'sw', i) for i in range(a.sweep)]
    with Pool(a.procs) as pool:
        res = pool.map(job, jobs, chunksize=1)
    k = 0
    short = {'nominal_translate': 'nomT', 'nominal_rotate': 'nomR', 'wrist_cross': 'wX', 'wrist_lost_dir': 'wL',
             'wrist_lost_dir_exact': 'wLx', 'boot_zero': 'boot', 'elbow_stretch': 'elb', 'shoulder_pass': 'sh',
             'joint_limit_roll': 'jlr', 'random_joystick': 'rj', 'random_joystick_fast': 'rjf'}
    for p in psets:
        R = res[k:k + len(names)]; k += len(names)
        S = res[k:k + a.sweep]; k += a.sweep
        print('PARAMS', json.dumps(p))
        print('  ' + ' '.join(f'{short[n]}:{r["progress"]:.3f}/{r["off"]:.3f}/{r["stuck"]:.2f}' for n, r in zip(names, R)))
        bad = [n for n, r in zip(names, R) if r['lim_viol'] or r['vel_viol'] or r['nan'] or r['jerky']]
        P = np.mean([r['progress'] for r in R]); O = np.mean([r['off'] for r in R]); St = np.mean([r['stuck'] for r in R])
        line = f'  VIS mean prog {P:.3f} off {O:.3f} stuck {St:.3f} qdd_max {max(r["qdd_pk"] for r in R):.1f} drift {max(r["drift"] for r in R):.4f} p99 {max(r["ms_p99"] for r in R):.2f} bad {bad}'
        if S:
            Ps = np.array([r['progress'] for r in S]); Os = np.array([r['off'] for r in S])
            line += (f'\n  SWEEP{a.sweep} prog {Ps.mean():.3f} p10 {np.percentile(Ps,10):.3f} min {Ps.min():.3f} off {Os.mean():.3f} p90 {np.percentile(Os,90):.3f} '
                     f'max {Os.max():.3f} stuck {np.mean([r["stuck"] for r in S]):.3f} jerky {sum(r["jerky"] for r in S)} '
                     f'lim {sum(r["lim_viol"]>0 for r in S)} vel {sum(r["vel_viol"]>0 for r in S)} nan {sum(r["nan"] for r in S)} drift {max(r["drift"] for r in S):.4f}')
        print(line)
