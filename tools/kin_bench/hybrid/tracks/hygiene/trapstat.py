"""For trap ids in a trap json: progress with params vs stop off, and u/resp at the end. usage: trapstat.py solver.py trap.json '<params>'"""
import json, os, sys
import numpy as np
ROOT = '/tmp/claude-1000/-home-arepo-s32/e67861f7-55a2-448d-9e4c-5f4692bfac35/scratchpad'
sys.path.insert(0, os.path.join(ROOT, 'hybrid')); sys.path.insert(0, os.path.join(ROOT, 'bench'))
import gates as G, run as R
kin = G.ArmKin(); mod = G.load(sys.argv[1]); params = json.loads(sys.argv[3]) if len(sys.argv) > 3 else {}
C = json.load(open(os.path.join(ROOT, 'trap', 'cases.json'))); cfgs = C['configs']; byid = {c['id']: c for c in C['cases']}
d = json.load(open(sys.argv[2]))
ids = [r['id'] for r in d['results'] if r['trap']]
def drive(c, p):
    v, w = np.array(c['v_world']), np.array(c['w_world'])
    q = np.array(cfgs[c['cfg']]['q0'], float); s = mod.make_solver(kin, G.DT, **p); s.reset(q.copy())
    tgt = np.concatenate([kin.R_world_base.T @ v, kin.R_world_base.T @ w]); cmd = np.zeros(6); us = []
    for t in range(100):
        cmd = np.concatenate([G.ramp(cmd[:3], tgt[:3], 1.5), G.ramp(cmd[3:], tgt[3:], 5.0)])
        q = np.asarray(s.step(q.copy(), cmd.copy()), float); i = s.info(); us.append((i['unwanted_ratio'], i.get('pin_responsibility', 0.0), i.get('stopped_infeasible')))
    return us
rows = []
for k in ids:
    c = byid[k]
    sc = dict(q0=cfgs[c['cfg']]['q0'], segs=[(0.3, np.array(c['v_world']), np.array(c['w_world'])), (0.7, np.array(c['v_world']), np.array(c['w_world']))])
    p_on = R.run_scenario(mod, kin, sc, params)['progress']; r_off = R.run_scenario(mod, kin, sc, dict(params, stop_creep=False))
    us = drive(c, params)
    st = [x for x in us if x[2]]
    u_st = np.median([x[0] for x in st]) if st else float('nan'); r_st = np.median([x[1] for x in st]) if st else float('nan')
    rows.append((k, c['cmd'], c['label_strict'], round(p_on, 3), round(r_off['progress'], 3), round(r_off['off'], 3), round(float(u_st), 2), round(float(r_st), 2), len(st)))
rows.sort(key=lambda r: r[6])
for r in rows: print('id=%d %-8s %-17s on=%.3f off_run=%.3f (off %.3f) u_stop=%.2f resp=%.2f stopped_ticks=%d' % r)
