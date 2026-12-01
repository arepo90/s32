"""HOLDOUT scenarios — candidates must not see these; verifiers run them to catch
solvers tuned to the visible set. Same format as bench/scenarios.py."""

import numpy as np

from scenarios import V, W, READY, _segs, random_segs  # bench/ is on sys.path via run.py

X, Y, Z = np.eye(3)
O = np.zeros(3)
STRETCH_Q3 = 2.9727   # elbow fully stretched (weighted sigma_min ~ 3e-4)


def build(kin):
    Rw = kin.R_world_base

    def world_axis(v):
        v = Rw @ v
        return v / np.linalg.norm(v)

    def axes_at(q):
        return kin.frames(np.asarray(q, float))[1]

    sc = {}
    q = [0.0, -1.7, 0.969, 0.0, 0.05, 0.0]
    z = axes_at(q)
    lost = world_axis(np.cross(z[3], z[4]))
    sc['chatter_wrist'] = dict(
        q0=q, note='Operator wiggles the stick along the lost wrist axis, sign flips every 0.3 s. '
                   'Look for oscillation / jerk / J4 thrashing.',
        segs=_segs(*[(0.3, O, (1 if i % 2 == 0 else -1) * W * lost) for i in range(10)], (0.5, O, O)))

    sc['stretch_wrist_combo'] = dict(
        q0=[0.0, -2.3, STRETCH_Q3, 0.0, 0.0, 0.0],
        note='Starts EXACTLY elbow-stretched AND wrist-straight (two singularities at once). '
             'Command inward, up, then a yaw and a pitch.',
        segs=_segs((1.0, -V * X, O), (1.0, V * Z, O), (1.0, O, W * Z), (1.0, O, W * Y), (0.5, O, O)))

    sc['reverse_at_boundary'] = dict(
        q0=READY, note='Push outward for 6 s (ends pinned at full stretch for ~3 s), then inward 2 s. '
                       'Inward progress after a long push is the stuck-at-boundary test.',
        segs=_segs((6.0, V * X, O), (2.0, -V * X, O), (0.5, O, O)))

    sc['slow_fine'] = dict(
        q0=[0.0, -1.7, 0.969, 0.0, 0.02, 0.0],
        note='10% stick fine positioning next to the wrist singularity: tiny translations + rotations.',
        segs=_segs((1.5, 0.1 * V * Y, O), (1.5, O, 0.1 * W * Z), (1.5, O, 0.1 * W * X), (1.5, -0.1 * V * Z, O),
                   (0.5, O, O)))

    sc['big_yaw'] = dict(
        q0=READY, note='Continuous yaw about world z for 5 s (2.5 rad): runs into J1/J4/J6 limits in some order.',
        segs=_segs((5.0, O, W * Z), (2.0, O, -W * Z), (0.5, O, O)))

    sc['random_holdout'] = dict(q0=READY, note='45 s random stick, unseen seed.', segs=random_segs(1234, 45.0, 1.0))
    sc['random_holdout_boot'] = dict(q0=[0.0] * 6, note='30 s random stick from the q=0 boot pose, unseen seed.',
                                     segs=random_segs(99, 30.0, 1.0))
    return sc
