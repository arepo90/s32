"""Re-run trapfind cases. usage: trapcase.py solver.py '<params>' list            -> straight-feasible traps from the last hygiene trap json
                                 trapcase.py solver.py '<params>' run ID [every]   -> per-tick trace"""
import json, os, sys, glob
import numpy as np
ROOT = '/tmp/claude-1000/-home-arepo-s32/e67861f7-55a2-448d-9e4c-5f4692bfac35/scratchpad'
sys.path.insert(0, os.path.join(ROOT, 'hybrid')); sys.path.insert(0, os.path.join(ROOT, 'bench'))
import gates as G, run as R
kin = G.ArmKin(); mod = G.load(sys.argv[1]); params = json.loads(sys.argv[2])
C = json.load(open(os.path.join(ROOT, 'trap', 'cases.json'))); cfgs = C['configs']; byid = {c['id']: c for c in C['cases']}
def q0of(c):
    cf = cfgs[c['cfg']]; return cf['q0'] if isinstance(cf, dict) else cf
if sys.argv[3] == 'list':
    tj = sys.argv[4]
    d = json.load(open(tj))
    for r in d['results']:
        if r['trap']:
            c = byid[r['id']]
            print(r['id'], c['cat'], c['cmd'], c['label_strict'], c['progress1'], c['off1'], c['near_limit'], c['lim_active_1st'], round(r['progress'], 3))
else:
    c = byid[int(sys.argv[4])]; every = int(sys.argv[5]) if len(sys.argv) > 5 else 5
    v, w = np.array(c['v_world']), np.array(c['w_world'])
    q = np.array(q0of(c), float); s = mod.make_solver(kin, G.DT, **params); s.reset(q.copy())
    tgt = np.concatenate([kin.R_world_base.T @ v, kin.R_world_base.T @ w]); cmd = np.zeros(6)
    print('q0', np.round(q, 3), c['cmd'], c['label'], c['label_strict'], 'p1', c['progress1'], 'off1', c['off1'], c['near_limit'])
    for t in range(100):
        cmd = np.concatenate([G.ramp(cmd[:3], tgt[:3], 1.5), G.ramp(cmd[3:], tgt[3:], 5.0)])
        qn = np.asarray(s.step(q.copy(), cmd.copy()), float)
        Ta, Tb = kin.fk(q), kin.fk(qn)
        xa = G.W @ np.concatenate([Tb[:3, 3] - Ta[:3, 3], G.rot_log(Tb[:3, :3] @ Ta[:3, :3].T)]) / G.DT
        wc = G.W @ cmd; nc = np.linalg.norm(wc); al = xa @ wc / nc
        if t % every == 0:
            i = s.info()
            print(f"t={t} al/c={al/nc:.2f} u={i['unwanted_ratio']:.2f} resp={i.get('pin_responsibility',0):.2f} pin={i.get('pinned')} sl={i['s_lin']:.2f} sa={i['s_ang']:.2f} g={i['swing_gate']:.2f} {i['active_ids']} '{i['limiting']}'")
        q = qn
