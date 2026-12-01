#!/usr/bin/env python3
"""Clean-stop check on stuck cases (progress<0.15): last 0.5 s of the 1 s press.
usage: blocked_check.py <res.json> <solver.py> [--labels BLOCKED_LIMIT,BLOCKED_WORKSPACE] [--out f.json]"""
import json, sys, collections, multiprocessing as mp
import numpy as np
SP = '/tmp/claude-1000/-home-arepo--claude-spares-spare-FgABJP/e67861f7-55a2-448d-9e4c-5f4692bfac35/scratchpad'
sys.path.insert(0, SP + '/bench')
from kin import ArmKin, rot_log  # noqa
import run as benchrun  # noqa
db = json.load(open(SP + '/trap/cases.json'))
CASES = {c['id']: c for c in db['cases']}
WT = np.array([1, 1, 1, .25, .25, .25])
PATH = sys.argv[2]


def one(cid):
    kin = ArmKin(); mod = benchrun.load_solver(PATH)
    c = CASES[cid]; q = np.array(db['configs'][c['cfg']]['q0'], float)
    S = mod.make_solver(kin, .01); S.reset(q.copy())
    Rw = kin.R_world_base
    tgt = np.concatenate([Rw.T @ np.array(c['v_world']), Rw.T @ np.array(c['w_world'])]); cmd = np.zeros(6)
    qds, al, of, cmdn = [], [], [], []
    for t in range(100):
        cmd = np.concatenate([benchrun.ramp(cmd[:3], tgt[:3], benchrun.A_LIN), benchrun.ramp(cmd[3:], tgt[3:], benchrun.A_ANG)])
        qn = np.asarray(S.step(q.copy(), cmd.copy()), float)
        if t >= 50:
            Ta, Tb = kin.fk(q), kin.fk(qn)
            xa = WT * np.concatenate([(Tb[:3, 3] - Ta[:3, 3]) / .01, rot_log(Tb[:3, :3] @ Ta[:3, :3].T) / .01])
            wc = WT * cmd; nc = np.linalg.norm(wc); ch = wc / nc
            a = xa @ ch
            al.append(a / nc); of.append(np.linalg.norm(xa - a * ch) / nc); qds.append((qn - q) / .01)
        q = qn
    qds = np.array(qds)
    big = np.abs(qds) > 0.05
    rev = int(np.sum((np.sign(qds[1:]) != np.sign(qds[:-1])) & big[1:] & big[:-1]))
    # slow oscillation: sign changes of the smoothed velocity of joints moving > 0.05 rad/s
    sm = np.array([np.convolve(qds[:, j], np.ones(5) / 5, 'valid') for j in range(6)]).T
    smb = np.abs(sm) > 0.05
    srev = int(np.sum((np.sign(sm[1:]) != np.sign(sm[:-1])) & (smb[1:] | smb[:-1])))
    atlim = [f'J{i+1}{"lo" if q[i]-kin.lower[i] < 0.01 else "hi"}' for i in range(6)
             if q[i] - kin.lower[i] < 0.01 or kin.upper[i] - q[i] < 0.01]
    return cid, dict(late_along=float(np.mean(al)), late_off=float(np.mean(of)), late_qdmax=float(np.abs(qds).max(1).mean()),
                     rev=rev, srev=srev, atlim=atlim)


if __name__ == '__main__':
    R = {r['id']: r for r in json.load(open(sys.argv[1]))['results']}
    labs = sys.argv[sys.argv.index('--labels') + 1].split(',') if '--labels' in sys.argv else ['BLOCKED_LIMIT', 'BLOCKED_WORKSPACE']
    ids = [i for i, r in R.items() if r['label_strict'] in labs and r['progress'] < 0.15]
    with mp.Pool(2) as p:
        out = dict(p.map(one, ids, chunksize=4))
    if '--out' in sys.argv:
        json.dump(out, open(sys.argv[sys.argv.index('--out') + 1], 'w'))
    for lab in labs:
        sub = [i for i in ids if R[i]['label_strict'] == lab]
        if not sub:
            continue
        o = [out[i] for i in sub]
        print(f'{lab}: n={len(sub)} late along {np.mean([x["late_along"] for x in o]):.3f} late off {np.mean([x["late_off"] for x in o]):.3f} '
              f'(max {np.max([x["late_off"] for x in o]):.3f}) late|qd|max mean {np.mean([x["late_qdmax"] for x in o]):.3f} '
              f'n(late|qd|>0.3)={sum(x["late_qdmax"] > 0.3 for x in o)} fast-rev cases={sum(x["rev"] > 0 for x in o)} slow-osc cases={sum(x["srev"] > 2 for x in o)}')
        print('   joints at limit at end:', collections.Counter(j for x in o for j in x['atlim']).most_common())
        print('   none at limit:', sum(not x['atlim'] for x in o))
        bad = sorted(sub, key=lambda i: -out[i]['late_qdmax'])[:8]
        for i in bad:
            print(f'   id {i} {R[i]["cat"]} {R[i]["cmd"]} prog {R[i]["progress"]:.3f} {out[i]}')
