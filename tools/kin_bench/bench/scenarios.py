"""Joystick-servo scenarios targeting the dicerox arm's singularities.

Each scenario = start config q0 + a piecewise-constant command schedule. Commands
are authored in the z-up WORLD frame (intuitive) and converted to base_link
twists by the harness. A rate limiter then ramps them like a real stick so that
no solver is penalised for the command's own steps.

Command segment: (duration_s, v_world[3] in m/s, w_world[3] in rad/s).
Special direction tokens are resolved at q0 by ``resolve`` (e.g. the wrist's lost
rotation axis), so scenarios stay correct if the URDF changes.
"""

import numpy as np

V = 0.15   # m/s   full-stick linear speed
W = 0.5    # rad/s full-stick angular speed

READY = [0.0, -1.7, 0.969, 0.0, -0.9, 0.0]     # EE ~0.36 m out; +/-0.15 m and +/-0.4 rad moves stay sigma>0.11
ZERO = [0.0] * 6                                # stowed boot pose: exact wrist singularity, elbow folded
SHOULDER = [0.0, -0.74, 1.34, 0.0, 0.7, 0.0]    # wrist centre 2.9 cm from the J1 axis

X, Y, Z = np.eye(3)
O = np.zeros(3)


def _segs(*items):
    return [(d, np.asarray(v, float), np.asarray(w, float)) for d, v, w in items]


def build(kin):
    Rw = kin.R_world_base

    def world_axis(base_vec):
        v = Rw @ base_vec
        return v / np.linalg.norm(v)

    def axes_at(q):
        _, z, _ = kin.frames(np.asarray(q, float))
        return z

    sc = {}

    sc['nominal_translate'] = dict(
        q0=READY, note='Well-conditioned translation. Expect along~1, off~0, no orientation drift.',
        segs=_segs((1.0, V * X, O), (1.0, V * Y, O), (1.0, V * Z, O),
                   (1.0, -V * X, O), (1.0, -V * Y, O), (1.0, -V * Z, O), (0.5, O, O)))

    sc['nominal_rotate'] = dict(
        q0=READY, note='Well-conditioned rotation about world axes. Expect along~1, off~0.',
        segs=_segs((0.8, O, W * X), (0.8, O, -W * X), (0.8, O, W * Y), (0.8, O, -W * Y),
                   (0.8, O, W * Z), (0.8, O, -W * Z), (0.5, O, O)))

    q = [0.0, -1.7, 0.969, 0.0, 0.5, 0.0]
    a5 = world_axis(axes_at(q)[4])
    sc['wrist_cross'] = dict(
        q0=q, note='Rotate about the J5 axis so J5 sweeps +0.5 -> -0.5 THROUGH the wrist '
                   'singularity. The command is always feasible: ideal solver keeps along~1 the whole way.',
        segs=_segs((2.0, O, -W * a5), (0.5, O, O)))

    for name, q, note in [
        ('wrist_lost_dir', [0.0, -1.7, 0.969, 0.0, 0.03, 0.0],
         'J5=0.03 (1.7 deg from wrist singularity), J4 centred. Command rotation about a4 x a5 '
         '(the axis the straight wrist cannot rotate about). Needs J4 to swing ~90 deg first; '
         'DLS crawls, MoveIt halts. Measures how much of the 1.5 rad command is achieved and at what cost.'),
        ('wrist_lost_dir_exact', [0.0, -1.7, 0.969, 0.8, 0.0, 0.0],
         'Same but EXACTLY singular (J5=0) and J4=0.8 so only one J4 swing direction fits the limits. '
         'Gradient/SVD tricks have a symmetric tie at exactly zero.'),
    ]:
        z = axes_at(q)
        lost = np.cross(z[3], z[4])
        lost = world_axis(lost / np.linalg.norm(lost))
        sc[name] = dict(q0=q, note=note, segs=_segs((3.0, O, W * lost), (0.5, O, O)))

    sc['boot_zero'] = dict(
        q0=ZERO, note='Start in the stowed boot pose q=0 (wrist exactly singular, elbow folded). '
                      'Must not NaN/explode; should escape and track.',
        segs=_segs((1.0, V * Z, O), (1.0, V * X, O), (1.0, O, W * Y), (1.0, O, W * Z),
                   (1.0, O, W * X), (0.5, O, O)))

    sc['elbow_stretch'] = dict(
        q0=READY, note='Drive outward past max reach (boundary singularity), slide along the boundary (+z), '
                       'then come back in. Must not stick at full stretch when the command reverses.',
        segs=_segs((4.0, V * X, O), (1.0, V * Z, O), (2.0, -V * X, O), (0.5, O, O)))

    sc['shoulder_pass'] = dict(
        q0=SHOULDER, note='Wrist centre 2.9 cm from the J1 axis; command sideways (+y) so J1 must spin '
                          '~v/r = 5 rad/s (> 1.5 rad/s limit). Tests velocity-limit handling near a '
                          'shoulder singularity: direction fidelity while saturated.',
        segs=_segs((1.5, V * Y, O), (1.5, -V * Y, O), (0.5, O, O)))

    q = READY
    a6 = world_axis(axes_at(q)[5])
    sc['joint_limit_roll'] = dict(
        q0=q, note='Roll about the tool axis until J6 hits its +/-90 deg limit (~3.1 s), keep pushing, '
                   'then add +z translation (must still track), then roll back. Zero limit violations '
                   'required; pushing into a limit should not cause unwanted motion.',
        segs=_segs((4.5, O, W * a6), (1.0, V * Z, W * a6), (1.5, O, -W * a6), (0.5, O, O)))

    sc['random_joystick'] = dict(q0=READY, note='60 s seeded random stick input.',
                                 segs=random_segs(1, 60.0, 1.0))
    sc['random_joystick_fast'] = dict(q0=READY, note='40 s seeded random stick input at 2x speed.',
                                      segs=random_segs(7, 40.0, 2.0))
    return sc


def random_segs(seed, total, scale):
    rng = np.random.default_rng(seed)
    out, t = [], 0.0
    while t < total:
        d = float(rng.uniform(0.4, 2.0))
        v, w = np.zeros(3), np.zeros(3)
        if rng.random() > 0.15:
            k = rng.integers(1, 4)
            for idx in rng.choice(6, size=k, replace=False):
                mag = float(rng.uniform(0.3, 1.0)) * rng.choice([-1, 1]) * scale
                if idx < 3:
                    v[idx] = V * mag
                else:
                    w[idx - 3] = W * mag
        out.append((d, v, w))
        t += d
    return out
