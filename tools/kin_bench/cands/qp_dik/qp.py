"""Small dense strictly-convex QP solver (Goldfarb-Idnani dual active set).

    minimise   0.5 x^T H x + g^T x
    subject to C x >= d          (rows of C are constraint normals)

H must be symmetric positive definite (the servo always adds damping, so it is).
Designed for ~8 variables and ~20 constraints: every iteration recomputes the
small reduced system from scratch (no Givens bookkeeping), which is plenty fast
at this size and much easier to port / audit. Returns (x, active_set, ok).

Reference: D. Goldfarb, A. Idnani, "A numerically stable dual method for solving
strictly convex quadratic programs", Math. Programming 27 (1983).
"""

import numpy as np


def solve_qp(H, g, C, d, max_iter=60, tol=1e-10):
    n = H.shape[0]
    L = np.linalg.cholesky(H)
    Linv = np.linalg.solve(L, np.eye(n))
    Hinv = Linv.T @ Linv
    x = -Hinv @ g                      # unconstrained minimiser
    m = C.shape[0]
    if m == 0:
        return x, [], True
    A = []                             # active constraint indices
    u = np.zeros(0)                    # their multipliers (>= 0)
    it = 0
    while it < max_iter:
        it += 1
        s = C @ x - d
        p = int(np.argmin(s))
        if s[p] >= -tol * (1.0 + abs(d[p])):
            return x, A, True
        if p in A:                      # numerically stuck on an active row
            return x, A, False
        n_p = C[p]
        u_plus = np.append(u, 0.0)
        while True:
            it += 1
            if A:
                N = C[A].T                         # n x k
                HN = Hinv @ N
                M = N.T @ HN                       # k x k
                Hnp = Hinv @ n_p
                try:
                    r = np.linalg.solve(M, N.T @ Hnp)
                except np.linalg.LinAlgError:
                    r = np.linalg.lstsq(M, N.T @ Hnp, rcond=None)[0]
                z = Hnp - HN @ r
            else:
                r = np.zeros(0)
                z = Hinv @ n_p
            # dual (partial) step length
            t1, k = np.inf, -1
            for j in range(len(A)):
                if r[j] > 1e-14:
                    tj = u_plus[j] / r[j]
                    if tj < t1:
                        t1, k = tj, j
            zn = float(z @ n_p)
            t2 = -(float(n_p @ x) - d[p]) / zn if zn > 1e-14 else np.inf
            t = min(t1, t2)
            if not np.isfinite(t):
                return x, A, False             # infeasible
            if np.isfinite(t2):
                x = x + t * z
            u_plus = u_plus + t * np.append(-r, 1.0)
            if t == t2:                         # full step: add p
                A.append(p)
                u = u_plus
                break
            # partial step: drop constraint k
            A.pop(k)
            u_plus = np.delete(u_plus, k)
            if it > max_iter:
                return x, A, False
    return x, A, False
