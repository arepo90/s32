"""Trace an nlp_pose case tick by tick.
usage: python3 trace.py <solver.py> <case_id> [every=5] [params_json]
"""
import json
import os
import sys

import numpy as np

S = '/tmp/claude-1000/-home-arepo--claude-spares-spare-FgABJP/e67861f7-55a2-448d-9e4c-5f4692bfac35/scratchpad'
sys.path.insert(0, os.path.join(S, 'bench'))
from kin import ArmKin, rot_log  # noqa
import run as benchrun  # noqa

DT, L = 0.01, 0.25
WT = np.diag([1, 1, 1, L, L, L])


def load_case(cid):
    db = json.load(open(os.path.join(S, 'trap/cases.json')))
    c = [c for c in db['cases'] if c['id'] == cid][0]
    c['q0'] = db['configs'][c['cfg']]['q0']
    return c


def main():
    path, cid = sys.argv[1], int(sys.argv[2])
    every = int(sys.argv[3]) if len(sys.argv) > 3 else 5
    params = json.loads(sys.argv[4]) if len(sys.argv) > 4 else {}
    kin = ArmKin()
    mod = benchrun.load_solver(path)
    c = load_case(cid)
    print('case', cid, c['cat'], c['cmd'], c['label'], c['label_strict'], 'p1', c['progress1'], 'off1', c['off1'],
          'near', c['near_limit'], 'lim1', c['lim_active_1st'], 'pf', c['reach_lim'].get('path_frac'))
    print('q0', np.round(c['q0'], 4))
    print('reach_lim q*', c['reach_lim']['q_star'], 'dq', c['reach_lim']['dq_inf'])
    print('reach_rel q*', c['reach_rel']['q_star'], 'past', c['reach_rel']['past_limits'])
    s = mod.make_solver(kin, DT, **params)
    q = np.array(c['q0'], float)
    s.reset(q.copy())
    Rw = kin.R_world_base
    tgt = np.concatenate([Rw.T @ np.array(c['v_world']), Rw.T @ np.array(c['w_world'])])
    cmd = np.zeros(6)
    tot_c = tot_a = tot_o = 0.0
    for k in range(100):
        cmd = np.concatenate([benchrun.ramp(cmd[:3], tgt[:3], 1.5), benchrun.ramp(cmd[3:], tgt[3:], 5.0)])
        qn = s.step(q.copy(), cmd.copy())
        Ta, Tb = kin.fk(q), kin.fk(qn)
        xa = WT @ np.concatenate([(Tb[:3, 3] - Ta[:3, 3]) / DT, rot_log(Tb[:3, :3] @ Ta[:3, :3].T) / DT])
        wc = WT @ cmd
        nc = np.linalg.norm(wc)
        ch = wc / nc
        al = xa @ ch
        of = np.linalg.norm(xa - al * ch)
        tot_c += nc; tot_a += al; tot_o += of
        if k % every == 0 or k < 3:
            L_ = getattr(s, 'last', {})
            print(f'{k:3d} prog={al / nc:+.3f} off={of / nc:.3f} dq={np.round((qn - q), 4)} '
                  + ' '.join(f'{kk}={vv:.3g}' for kk, vv in L_.items() if isinstance(vv, (int, float))))
        q = qn
    print('total progress', tot_a / tot_c, 'off', tot_o / tot_c)
    print('q_final', np.round(q, 4))


if __name__ == '__main__':
    main()
