"""Faithful emulation of arm_servo/servo_node.py _tick() around a bench solver (operator-lens verifier).

Mirrors the node: ramp (1.5 m/s^2, 5 rad/s^2) of the WORLD-frame command; on release step the solver with
zero twist until it stops moving (max|dq| <= 1e-6) or 0.5 s elapse, then hold exactly and solver.reset(q);
_publish clamps the step to vmax*dt and the URDF limits and resets the solver if the clamp changed anything.
"""
import importlib.util
import os
import sys

import numpy as np

SP = '/tmp/claude-1000/-home-arepo-s32/e67861f7-55a2-448d-9e4c-5f4692bfac35/scratchpad'
sys.path.insert(0, os.path.join(SP, 'bench'))
from kin import ArmKin, rot_log  # noqa: E402

DT = 0.01
WT = np.array([1, 1, 1, .25, .25, .25])
V, WR = 0.15, 0.5
MERGED = os.path.join(SP, 'hybrid/merged/solver.py')
BASE = os.path.join(SP, 'cands/qp_dik/solver.py')


def load(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    sys.path.insert(0, os.path.dirname(os.path.abspath(path)))
    spec.loader.exec_module(mod)
    return mod


def ramp(cur, tgt, step):
    d = tgt - cur
    n = np.linalg.norm(d)
    return tgt.copy() if n <= step else cur + d * (step / n)


class Node:
    def __init__(self, mod, kin, q0, params=None):
        self.kin = kin
        self.s = mod.make_solver(kin, DT, **(params or {}))
        self.q = np.asarray(q0, float).copy()
        self.s.reset(self.q.copy())
        self.cmd = np.zeros(6)
        self.idle = True
        self.settle = 0
        self.clamps = 0
        self.resets = 0
        self.hard_holds = []      # |qd| (max joint) at the tick the node force-holds after 0.5 s of settle

    def tick(self, tgt_world):
        """tgt_world: [v(3) world, w(3) world]. Returns (q_new, twist_base or None (not stepped), stepped)."""
        k = self.kin
        self.cmd[:3] = ramp(self.cmd[:3], tgt_world[:3], 1.5 * DT)
        self.cmd[3:] = ramp(self.cmd[3:], tgt_world[3:], 5.0 * DT)
        Rbw = k.R_world_base.T
        if not np.any(self.cmd):
            if not self.idle:
                if self.settle < 50:
                    self.settle += 1
                    qn = np.asarray(self.s.step(self.q.copy(), np.zeros(6)), float).reshape(6)
                    if np.max(np.abs(qn - self.q)) > 1e-6:
                        self._publish(qn)
                        return self.q, np.zeros(6), 'settle'
                else:
                    self.hard_holds.append(float(np.max(np.abs(self.last_qd))))
                self.idle = True
                self.settle = 0
                self.s.reset(self.q.copy())
                self.resets += 1
            self.last_qd = np.zeros(6)
            return self.q, None, 'idle'
        self.idle = False
        self.settle = 0
        tw = np.concatenate([Rbw @ self.cmd[:3], Rbw @ self.cmd[3:]])
        qn = np.asarray(self.s.step(self.q.copy(), tw), float).reshape(6)
        self._publish(qn)
        return self.q, tw, 'active'

    def _publish(self, qn):
        k = self.kin
        if not np.all(np.isfinite(qn)):
            qn = self.q.copy()
            self.s.reset(qn.copy())
            self.resets += 1
        step = np.clip(qn - self.q, -k.vmax * DT, k.vmax * DT)
        qnew = np.clip(self.q + step, k.lower, k.upper)
        if not np.allclose(qnew, qn, atol=1e-9):
            self.clamps += 1
            self.s.reset(qnew.copy())
        self.last_qd = (qnew - self.q) / DT
        self.q = qnew


def tool_delta(kin, qa, qb):
    Ta, Tb = kin.fk(qa), kin.fk(qb)
    return np.concatenate([Tb[:3, 3] - Ta[:3, 3], rot_log(Tb[:3, :3] @ Ta[:3, :3].T)])


def drive(mod, kin, q0, segs, params=None):
    """segs: list of (dur, v_world, w_world). Returns dict of per-tick arrays."""
    n = Node(mod, kin, q0, params)
    Q, TW, MODE, TGT = [n.q.copy()], [], [], []
    for dur, v, w in segs:
        tgt = np.concatenate([v, w])
        for _ in range(int(round(dur / DT))):
            q, tw, mode = n.tick(tgt)
            Q.append(q.copy())
            TW.append(np.zeros(6) if tw is None else tw)
            MODE.append(mode)
            TGT.append(tgt.copy())
    return dict(Q=np.array(Q), TW=np.array(TW), MODE=MODE, TGT=np.array(TGT), node=n)


def analyse(kin, r, stick_norm=None):
    """Operator metrics. stick fraction per tick = max(|v|/V, |w|/WR) of the ramped base twist."""
    Q, TW, MODE = r['Q'], r['TW'], r['MODE']
    n = len(TW)
    cd = al = of = jt = tm = 0.0
    stuck, run, runs = 0, 0, []
    cmd_ticks = 0
    rot_unasked = []   # (rad/s) during pure-translation commands
    tr_unasked = []    # (m/s)  during pure-rotation commands
    j4_fast_small = 0  # ticks with |qd4| > 0.75 rad/s while stick < 30 %
    j4_max_small = 0.0
    settle_motion = 0.0
    qd = np.diff(Q, axis=0) / DT
    for k in range(n):
        x = tool_delta(kin, Q[k], Q[k + 1])
        xa = WT * x
        tw = TW[k]
        wc = WT * tw * DT
        nc = np.linalg.norm(wc)
        if MODE[k] == 'settle':
            settle_motion += float(np.linalg.norm(xa))
        if MODE[k] != 'active':
            if run:
                runs.append(run)
            run = 0
            continue
        jt += float(np.sum(np.abs(Q[k + 1] - Q[k])))
        tm += float(np.linalg.norm(xa))
        if nc > 0.01 * DT:
            a = float(xa @ wc) / nc
            cd += nc
            al += a
            of += float(np.linalg.norm(xa - a * wc / nc))
            cmd_ticks += 1
            st = a / nc < 0.1
            stuck += st
            run = run + 1 if st else (runs.append(run) or 0) if run else 0
        stick = max(np.linalg.norm(tw[:3]) / V, np.linalg.norm(tw[3:]) / WR)
        if np.linalg.norm(tw[3:]) < 1e-9 and np.linalg.norm(tw[:3]) > 1e-9:
            rot_unasked.append(np.linalg.norm(x[3:]) / DT)
        if np.linalg.norm(tw[:3]) < 1e-9 and np.linalg.norm(tw[3:]) > 1e-9:
            tr_unasked.append(np.linalg.norm(x[:3]) / DT)
        if stick < 0.3:
            j4_max_small = max(j4_max_small, abs(qd[k, 3]))
            j4_fast_small += abs(qd[k, 3]) > 0.75
    if run:
        runs.append(run)
    qdd = np.diff(qd, axis=0) / DT
    lim = int(np.sum(np.any((Q < kin.lower - 1e-6) | (Q > kin.upper + 1e-6), axis=1)))
    vel = int(np.sum(np.any(np.abs(qd) > 1.02 * kin.vmax, axis=1)))
    return dict(progress=al / cd if cd else None, off=of / cd if cd else None,
                stuck=stuck / max(cmd_ticks, 1), freeze_max_s=max(runs) * DT if runs else 0.0,
                freezes_gt1s=sum(1 for x in runs if x >= 100), whip=jt / max(tm, 1e-9),
                rot_unasked_p99=float(np.percentile(rot_unasked, 99)) if rot_unasked else 0.0,
                tr_unasked_p99=float(np.percentile(tr_unasked, 99)) if tr_unasked else 0.0,
                j4_max_small=j4_max_small, j4_fast_small=j4_fast_small,
                qdd_max=float(np.max(np.abs(qdd))) if len(qdd) else 0.0,
                jerky=int(np.sum(np.max(np.abs(qdd), axis=1) > 30.0)) if len(qdd) else 0,
                settle_motion=settle_motion, viol=lim + vel, clamps=r['node'].clamps,
                hard_holds=len(r['node'].hard_holds),
                hard_hold_qd=max(r['node'].hard_holds) if r['node'].hard_holds else 0.0)


def random_segs(seed, total, scale=1.0, p_idle=0.15, dmin=0.4, dmax=2.0):
    rng = np.random.default_rng(seed)
    out, t = [], 0.0
    while t < total:
        d = float(rng.uniform(dmin, dmax))
        v, w = np.zeros(3), np.zeros(3)
        if rng.random() > p_idle:
            k = rng.integers(1, 4)
            for idx in rng.choice(6, size=k, replace=False):
                mag = float(rng.uniform(0.3, 1.0)) * rng.choice([-1, 1]) * scale
                if idx < 3:
                    v[idx] = V * mag
                else:
                    w[idx - 3] = WR * mag
        out.append((d, v, w))
        t += d
    return out
