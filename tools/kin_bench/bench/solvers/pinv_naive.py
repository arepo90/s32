"""Sanity check: raw pseudo-inverse, no damping, no limits (should misbehave)."""
import numpy as np


class P:
    def __init__(self, kin, dt):
        self.kin, self.dt = kin, dt

    def reset(self, q0):
        pass

    def step(self, q, twist):
        return q + np.linalg.pinv(self.kin.jacobian(q), rcond=1e-6) @ twist * self.dt


def make_solver(kin, dt, **params):
    return P(kin, dt)
