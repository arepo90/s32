"""Pluggable differential-kinematics solvers.

Every module here follows one contract (the same one the offline benchmark
uses, so a benchmarked solver drops in unchanged):

    make_solver(kin, dt, **params) -> solver
    solver.reset(q0)                  # re-seed internal state (after a jump / pose move)
    solver.step(q, twist) -> q_next   # q = previous command, twist = [v; w] in kin's base frame

``kin`` is an ``arm_servo.kinematics.ArmKin``. Pick the module with the servo
node's ``solver`` parameter.
"""

import importlib
import pkgutil


def available():
    return sorted(m.name for m in pkgutil.iter_modules(__path__) if not m.name.startswith('_'))


def load(name):
    if name not in available():
        raise ValueError(f'unknown solver "{name}"; available: {", ".join(available())}')
    return importlib.import_module(f'{__name__}.{name}')
