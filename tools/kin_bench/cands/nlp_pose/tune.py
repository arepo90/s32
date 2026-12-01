"""Run all visible scenarios + first N sweep episodes in parallel for a list of param sets.
usage: tune.py solver.py '[{params}, ...]' [n_sweep]"""
import sys, os, json
import numpy as np
from multiprocessing import Pool
ROOT = '/tmp/claude-1000/-home-arepo--claude-spares-spare-FgABJP/e67861f7-55a2-448d-9e4c-5f4692bfac35/scratchpad'
sys.path.insert(0, os.path.join(ROOT, 'bench'))
import warnings; warnings.filterwarnings('ignore')
from kin import ArmKin
import run, scenarios

def job(args):
    path, params, kind, key, q0 = args
    kin = ArmKin(); mod = run.load_solver(path)
    if kind == 'sc':
        sc = scenarios.build(kin)[key]
    else:
        sc = dict(q0=q0, segs=scenarios.random_segs(10_000 + 5 * 1000 + key, 4.0, 1.0))
    r = run.run_scenario(mod, kin, sc, params)
    return (json.dumps(params), kind, key, r)

if __name__ == '__main__':
    path = sys.argv[1]; plist = json.loads(sys.argv[2]); ns = int(sys.argv[3]) if len(sys.argv) > 3 else 60
    kin = ArmKin(); rng = np.random.default_rng(5)
    q0s = [rng.uniform(kin.lower + 0.05, kin.upper - 0.05) for _ in range(ns)]
    names = list(scenarios.build(kin).keys())
    jobs = []
    for p in plist:
        jobs += [(path, p, 'sc', nm, None) for nm in sorted(names, key=lambda x: -('random' in x))]
        jobs += [(path, p, 'sw', i, q0s[i]) for i in range(ns)]
    with Pool(15) as pool:
        out = pool.map(job, jobs, chunksize=1)
    short = dict(nominal_translate='nT', nominal_rotate='nR', wrist_cross='wX', wrist_lost_dir='wL', wrist_lost_dir_exact='wE',
                 boot_zero='bz', elbow_stretch='el', shoulder_pass='sh', joint_limit_roll='jl', random_joystick='r1', random_joystick_fast='r2')
    for p in plist:
        key = json.dumps(p)
        rs = [o for o in out if o[0] == key]
        line = ''
        for o in rs:
            if o[1] == 'sc':
                r = o[3]
                bad = '' if (r['lim_viol'] == 0 and r['vel_viol'] == 0 and not r['nan']) else '!'
                line += f"{short[o[2]]}={r['progress']:.2f}/{r['off']:.2f}{bad} "
        sw = [o[3] for o in rs if o[1] == 'sw']
        P = np.array([e['progress'] for e in sw]); Of = np.array([e['off'] for e in sw])
        st = np.mean([e['stuck'] for e in sw]); jk = sum(e['jerky'] for e in sw)
        bad = sum((e['lim_viol'] > 0) or (e['vel_viol'] > 0) or e['nan'] for e in sw)
        dr = max(e['drift'] for e in sw)
        print(key)
        print('   ', line)
        print(f'    SWEEP{ns}: prog={P.mean():.3f} p10={np.percentile(P,10):.3f} off={Of.mean():.3f} off90={np.percentile(Of,90):.3f} stuck={st:.3f} jerky={jk} bad={bad} drift={dr:.4f}')
