"""Shared helpers for verify_traps probes (read-only use of gates/bench)."""
import os
import sys
import warnings

warnings.filterwarnings('ignore')
import numpy as np  # noqa: E402

ROOT = '/tmp/claude-1000/-home-arepo-s32/e67861f7-55a2-448d-9e4c-5f4692bfac35/scratchpad'
sys.path.insert(0, os.path.join(ROOT, 'hybrid'))
sys.path.insert(0, os.path.join(ROOT, 'trap'))
import gates  # noqa: E402
from kin import ArmKin, rot_log  # noqa: E402

MERGED = os.path.join(ROOT, 'hybrid/verify_traps/solver_snapshot.py')
BASE = os.path.join(ROOT, 'cands/qp_dik/solver.py')
kin = ArmKin()
DT = 0.01
READY = gates.READY
X, Y, Z = np.eye(3)
O = np.zeros(3)
V, WR = gates.V, gates.WR


def load(path):
    return gates.load(path)


def node_episode(mod, q0, segs, params=None, reset_on_hold=True, ramped=True):
    """Like gates.episode, but also emulates the node's 'after 0.5 s of zero twist: hold + reset(q)'."""
    params = params or {}
    s = mod.make_solver(kin, DT, **params)
    q = np.asarray(q0, float).copy()
    s.reset(q.copy())
    Rw = kin.R_world_base
    cmd = np.zeros(6)
    Q, C, holding, zero_t = [q.copy()], [], False, 0
    for dur, v, w in segs:
        tgt = np.concatenate([Rw.T @ v, Rw.T @ w])
        for _ in range(int(round(dur / DT))):
            cmd = np.concatenate([gates.ramp(cmd[:3], tgt[:3], 1.5), gates.ramp(cmd[3:], tgt[3:], 5.0)]) \
                if ramped else tgt.copy()
            if not np.any(cmd):
                zero_t += 1
            else:
                if holding:
                    holding = False
                zero_t = 0
            if holding:
                pass                      # node holds exactly
            elif zero_t > 50 and reset_on_hold:
                holding = True
                s.reset(q.copy())
            else:
                q = np.asarray(s.step(q.copy(), cmd.copy()), float).reshape(6)
            Q.append(q.copy())
            C.append(cmd.copy())
    return np.array(Q), np.array(C)


def met(Q, C, sl=slice(None)):
    return gates.metrics(kin, Q, C, sl)


def viol(Q):
    return gates.violations(kin, Q)


def tool_p(q):
    return kin.fk(np.asarray(q, float))[:3, 3]


def qdd_peak(Q):
    qd = np.diff(Q, axis=0) / DT
    return float(np.max(np.abs(np.diff(qd, axis=0)) / DT)) if len(qd) > 1 else 0.0


def qd_peak(Q):
    return float(np.max(np.abs(np.diff(Q, axis=0)) / DT))
