"""P5: after the P4 flip sequence, is the arm recoverable? From the end pose, a fresh solver (node reset)
is given each of 12 stick commands for 2 s. Also: the same P4 sequence without the node reset.
usage: p5_flip_escape.py"""
import json
import numpy as np
from common import load, node_episode, READY, X, Y, Z, O, V, WR, met, viol, MERGED, BASE
segs = [(4.0, V * X, O), (0.5, V * Z, O), (0.7, O, O), (1.0, V * X, O), (2.0, -V * X, O), (0.5, O, O)]
res = {}
for tag, path, prm in (('merged', MERGED, {}), ('base', BASE, {})):
    mod = load(path)
    for rr in (True, False):
        Q, C = node_episode(mod, READY, segs, prm, reset_on_hold=rr)
        res[f'{tag}:reset{rr}:inward'] = round(met(Q, C, slice(620, 820))['progress'], 3)
        res[f'{tag}:reset{rr}:qend'] = [round(float(x), 4) for x in Q[-1]]
    qs = np.array(res[f'{tag}:resetTrue:qend'])
    for nm, v, w in (('-x', -V * X, O), ('+x', V * X, O), ('+y', V * Y, O), ('-y', -V * Y, O), ('+z', V * Z, O),
                     ('-z', -V * Z, O), ('+roll', O, WR * X), ('-roll', O, -WR * X), ('+pitch', O, WR * Y),
                     ('-pitch', O, -WR * Y), ('+yaw', O, WR * Z), ('-yaw', O, -WR * Z)):
        Q, C = node_episode(mod, qs, [(2.0, v, w), (0.5, O, O)], prm)
        res[f'{tag}:from_flip:{nm}'] = round(met(Q, C)['progress'], 3)
    # merged-only: same start pose but with base solver to see if the pose itself is the problem
    print({k: v for k, v in res.items() if k.startswith(tag)}, flush=True)
# cross-check: base solver driven from the MERGED stuck pose
mod = load(BASE)
qs = np.array(res['merged:resetTrue:qend'])
for nm, v in (('-x', -V * X), ('-z', -V * Z), ('+z', V * Z)):
    Q, C = node_episode(mod, qs, [(2.0, v, O), (0.5, O, O)])
    res[f'base_from_merged_flip:{nm}'] = round(met(Q, C)['progress'], 3)
print({k: v for k, v in res.items() if k.startswith('base_from')})
json.dump(res, open(__file__.replace('.py', '.json'), 'w'), indent=1)
