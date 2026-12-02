"""Flag ablation on p6 combo cases. usage: combo_ablate.py pose|cmd ..."""
import sys
import numpy as np
from common import load, kin, gates, MERGED, BASE, met, qdd_peak
import trapfind as tf
import importlib.util
spec = importlib.util.spec_from_file_location('p6', __file__.replace('combo_ablate.py', 'p6_combos.py'))
src = open(spec.origin).read().split('solvers = dict')[0]
ns = {}
exec(src.replace('from common import', 'from common import'), ns)
POSES = ns['POSES']
FLAGS = ['sw_prop', 'sw_branch', 'sw_couple', 'elbow_urdf', 'elbow_probe', 'elbow_recentre', 'sh_escape',
         'boot_unfold', 'stop_creep', 'pin_probe', 'hygiene', 'creep_budget', 'elbow_cross']
m, b = load(MERGED), load(BASE)
for a in sys.argv[1:]:
    pn, cn = a.split('|')
    q0 = np.clip(np.array(POSES[pn], float), kin.lower, kin.upper)
    v, w = tf.command_world(kin, q0, cn)
    out = []
    for name, mod, p in [('base', b, {}), ('all', m, {})] + [('-' + f, m, {f: False}) for f in FLAGS]:
        Q, C = gates.episode(mod, kin, q0, [(1.5, v, w), (0.5, 0 * v, 0 * w)], p)
        mm = met(Q, C)
        k = int(np.argmax(np.max(np.abs(np.diff(np.diff(Q, axis=0), axis=0)), axis=1)))
        out.append(f"{name}={mm['progress']:.2f}/w{mm['whip']:.0f}/a{qdd_peak(Q):.0f}@{k}")
    print(a, ' '.join(out), flush=True)
