"""null_escape, permissive operating point: identical algorithm to solver.py, but the
joint-limit re-solve tolerates more unwanted motion (beta_lim 1.0 instead of 1.5), i.e.
it keeps moving along the feasible part of the command when a joint is pinned at a limit.
Trade-off vs solver.py on the sweep: more progress / fewer stuck ticks, more 'off'."""
import importlib.util
import os

_spec = importlib.util.spec_from_file_location(
    'null_escape_core', os.path.join(os.path.dirname(os.path.abspath(__file__)), 'solver.py'))
_core = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_core)

OVERRIDES = dict(beta_lim=1.0)


def make_solver(kin, dt, **params):
    p = dict(OVERRIDES)
    p.update(params)
    return _core.make_solver(kin, dt, **p)
