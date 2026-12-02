# From the offline solver benchmark: qp_dik + 8 grafts (tools/kin_bench/hybrid/final), adversarially verified; see NOTES.md there.
"""qp_hybrid (qp_dik + grafts): constrained-QP differential-IK joystick servo for the dicerox 6R arm.

Every 10 ms tick solves one small strictly-convex QP over

    x = [qdot (6), s_lin, s_ang]

    min  || P W (J qdot - S v - k_fb e) ||^2                      task (S = diag(s_lin I3, s_ang I3))
       + rho_l |P W v_lin|^2 (1 - s_lin)^2 + rho_a |P W v_ang|^2 (1 - s_ang)^2    "slowing down" cost
       + qdot^T (D_sdls + mu I) qdot                                 selective damping (weak)
       + mu_sw g (n0 . qdot - r_sw)^2                                wrist reconfiguration bias (gated)
    s.t. lb <= qdot <= ub      velocity box ∩ position dampers ∩ elbow keep-out ∩ accel box
         0 <= s_lin, s_ang <= 1
         [optional] sigma_min velocity dampers (NEO style; off by default, see NOTES.md)

The slack scales s make the QP *direction-preserving*: when the joint box cannot
deliver the command it slows the command down instead of bending it. W is the
metric weight (angular rows x L), P a priority weight.

Solver: an in-file Goldfarb-Idnani dual active-set QP (exact, ~8 vars), with a
fast exit when the unconstrained optimum is already feasible.
"""

import math

import numpy as np
from scipy.linalg import lapack as _lapack


# ----------------------------------------------------------------------------
# small helpers
# ----------------------------------------------------------------------------
def _skew(v):
    return np.array([[0.0, -v[2], v[1]], [v[2], 0.0, -v[0]], [-v[1], v[0], 0.0]])


def _rot_exp(w):
    th = math.sqrt(float(w @ w))
    if th < 1e-12:
        return np.eye(3)
    K = _skew(w / th)
    return np.eye(3) + math.sin(th) * K + (1.0 - math.cos(th)) * (K @ K)


def _rot_log(R):
    c = min(max((R[0, 0] + R[1, 1] + R[2, 2] - 1.0) / 2.0, -1.0), 1.0)
    th = math.acos(c)
    v = np.array([R[2, 1] - R[1, 2], R[0, 2] - R[2, 0], R[1, 0] - R[0, 1]])
    if th < 1e-7:
        return 0.5 * v
    if math.pi - th < 1e-4:
        A = (R + np.eye(3)) / 2.0
        k = int(np.argmax(np.diag(A)))
        ax = A[:, k] / math.sqrt(max(A[k, k], 1e-12))
        return ax * th
    return th / (2.0 * math.sin(th)) * v


def _smooth(x):
    """C1 smoothstep on [0, 1]."""
    x = min(max(x, 0.0), 1.0)
    return x * x * (3.0 - 2.0 * x)


def _spd_inv(H):
    # LAPACK potrf/potri: single-threaded path. (np.linalg.inv / solve(A, I) go through a
    # multi-RHS OpenBLAS path whose thread hand-off costs milliseconds on a loaded CPU.)
    c, info = _lapack.dpotrf(H, lower=1)
    if info == 0:
        r, info = _lapack.dpotri(c, lower=1)
        if info == 0:
            r = np.tril(r)
            return r + np.tril(r, -1).T
    return np.linalg.pinv(H)


def solve_qp(H, g, C, d, max_iter=80):
    """min 0.5 x'Hx + g'x  s.t.  C x >= d.  Goldfarb-Idnani dual active set.

    H must be SPD. Returns (x, active, ok). Rebuilds the small reduced system each
    iteration (no Givens updates): trivial at this size and easy to port/audit.
    """
    Hinv = _spd_inv(H)
    x = -Hinv @ g
    m = C.shape[0]
    if m == 0:
        return x, [], True
    A, u = [], np.zeros(0)
    it = 0
    while it < max_iter:
        it += 1
        s = C @ x - d
        p = int(np.argmin(s))
        if s[p] >= -1e-10 * (1.0 + abs(d[p])):
            return x, A, True
        if p in A:
            return x, A, False
        n_p = C[p]
        u_plus = np.append(u, 0.0)
        while True:
            it += 1
            Hnp = Hinv @ n_p
            if A:
                N = C[A].T
                HN = Hinv @ N
                M = N.T @ HN
                try:
                    r = np.linalg.solve(M, N.T @ Hnp)
                except np.linalg.LinAlgError:
                    r = np.linalg.lstsq(M, N.T @ Hnp, rcond=None)[0]
                z = Hnp - HN @ r
            else:
                r = np.zeros(0)
                z = Hnp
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
                return x, A, False
            if np.isfinite(t2):
                x = x + t * z
            u_plus = u_plus + t * np.append(-r, 1.0)
            if t == t2:
                A.append(p)
                u = u_plus
                break
            A.pop(k)
            u_plus = np.delete(u_plus, k)
            if it > max_iter:
                return x, A, False
    return x, A, False


# ----------------------------------------------------------------------------
# fast kinematics (all dicerox joint axes are +/- local z)
# ----------------------------------------------------------------------------
class _FastKin:
    def __init__(self, kin):
        self.Ro = [T[:3, :3].copy() for T in kin.origins]
        self.po = [T[:3, 3].copy() for T in kin.origins]
        self.sg = []
        self.generic = False
        for a in kin.axes:
            if abs(a[0]) > 1e-12 or abs(a[1]) > 1e-12:
                self.generic = True
            self.sg.append(1.0 if a[2] > 0 else -1.0)
        self.kin = kin

    def frames(self, q):
        """(R_ee, p_ee, z[6], p[6]) in base_link, same conventions as ArmKin.frames."""
        if self.generic:
            T, z, p = self.kin.frames(q)
            return T[:3, :3], T[:3, 3], z, p
        R = np.eye(3)
        pos = np.zeros(3)
        z = np.empty((6, 3))
        pj = np.empty((6, 3))
        for i in range(6):
            pos = pos + R @ self.po[i]
            R = R @ self.Ro[i]
            z[i] = self.sg[i] * R[:, 2]
            pj[i] = pos
            th = self.sg[i] * q[i]
            c, s = math.cos(th), math.sin(th)
            c0 = R[:, 0].copy()
            R[:, 0] = c * c0 + s * R[:, 1]
            R[:, 1] = c * R[:, 1] - s * c0
        return R, pos, z, pj

    @staticmethod
    def jac(pe, z, pj):
        J = np.empty((6, 6))
        J[:3] = np.cross(z, pe - pj).T
        J[3:] = z.T
        return J


# ----------------------------------------------------------------------------
class QPServo:
    def __init__(self, kin, dt,
                 L=0.25,              # m, angular-row weight (same as the benchmark metric)
                 w_lin=1.0,           # task priority weight, translation rows
                 w_ang=1.0,           # task priority weight, rotation rows
                 rho_l=10.0,          # cost of slowing translation (x |Wv|^2) vs. off-direction error
                 rho_a=10.0,          # cost of slowing rotation
                 sigma0=0.04,         # selective-damping onset (weighted sigma)
                 lam_max=0.01,        # peak per-mode damping
                 mu=1e-5,             # isotropic regularisation
                 vmax_frac=0.995,     # fraction of kin.vmax used as the hard velocity box
                 amax=20.0,           # rad/s^2 acceleration box (soft: yields to position bounds)
                 a_lim=8.0,           # rad/s^2 braking decel used by the joint-limit dampers
                 lim_margin=0.0,      # rad, extra margin inside the URDF limits
                 elbow_q3=2.9727,     # stretched-elbow angle (boundary singularity)
                 elbow_margin=0.10,   # rad, keep-out half-band around full stretch
                 a_elb=3.0,           # rad/s^2 braking decel toward the elbow band
                 k_fb=5.0,            # 1/s CLIK gain on the integrated reference
                 leash_p=0.01,        # m   max tracked position error (anti wind-up)
                 leash_r=0.04,        # rad max tracked orientation error
                 beta_ref=1.0,        # 0: reference = integrated scaled command; 1: = predicted motion
                 swing=True,          # wrist reconfiguration bias for the lost wrist direction
                 mu_sw=0.02,          # weight of the swing bias
                 k_sw=4.0,            # 1/s swing gain toward the alignment angle
                 v_sw=1.45,           # rad/s swing speed cap
                 need0=1.0,           # gate opens when the direct J4/J6 rate would be need0 x vcap
                 need_w=1.0,          # ... and is fully open at (need0 + need_w) x vcap
                 sw_vcap=1.0,         # rad/s reference J4/J6 rate for the "need" ratio
                 sw_margin=0.04,      # rad, keep swing targets off the J4/J6 limits
                 sw_demand=0.03,      # rad/s in-plane wrist demand for a fully open gate
                 q5_on=0.12,          # rad, swing allowed only while |q5| < q5_on + q5_w
                 q5_w=0.15,
                 adapt=True,          # shrink the slow-down reward when the QP would add unwanted motion
                 u0=0.2,              # unwanted/along ratio where shrinking starts
                 u1=0.7,              # ... and is complete
                 rho_lo=0.05,         # rho multiplier at u1
                 u_pow=0.0,           # beyond u1 the multiplier keeps falling as (u1/u)^u_pow
                 neo=False,           # sigma_min velocity damper (NEO-style), experiment only
                 neo_si=0.03, neo_ss=0.005, neo_xi=0.5,
                 # --- graft #7 boot-corner unfold (see _unfold_terms) ---
                 boot_unfold=True,    # posture cost pulling J2/J3 off their stowed limits when stalled there
                 bu_band=0.5,         # rad, corner proximity band below J2 upper / above J3 lower limit
                 bu_s_on=0.5,         # stall when min commanded-group slack scale (prev tick) <= this
                 bu_s_w=0.3,          # ... fades out linearly-smooth up to bu_s_on + bu_s_w
                 bu_w=0.1,            # posture weight (x level) on qd2/qd3
                 bu_v=0.6,            # rad/s cap of the preferred unfold rate (well below vmax)
                 bu_k=3.0,            # 1/s unfold gain toward the target offset
                 bu_off2=0.8,         # rad, J2 unfold target below its upper limit
                 bu_off3=0.8,         # rad, J3 unfold target above its lower limit
                 bu_cmin=-0.2,        # per-joint along-command cosine where the pull starts ...
                 bu_cw=0.3,           # ... and is full at bu_cmin + bu_cw
                 bu_rise=0.1,         # s, level rise time
                 bu_fall=0.5,         # s, level fall time
                 bu_relax=3.0,        # unwanted-ratio relaxation in the corner: u_eff = u / (1 + bu_relax*level)
                 bu_ang=0.5,          # share of the angular slack in the stall signal (0: translation stall only)
                 # ---- [ELBOW TRACK, graft #6] elbow branch safety + shoulder escape probe
                 elbow_urdf=True,     # q3* from the URDF (golden-section on reach) instead of elbow_q3
                 elbow_probe=True,    # q0/resync within elbow_tie of q3*: pick the branch by a two-sided probe
                 elbow_tie=0.02,      # rad
                 elbow_recentre=True, # q inside the keep-out band (q0 / resync): leave it at bounded speed
                 v_rc=0.3,            # rad/s re-centre speed cap (only while the stick is active)
                 k_rc=3.0,            # 1/s re-centre gain on the band penetration
                 a_rc=5.0,            # rad/s^2 re-centre speed ramp (no velocity step)
                 sh_escape=True,      # shoulder escape: move the wrist centre off the J1 axis
                 sh_rot=0.0,          # share of the rotation-induced wrist-centre demand (w x r) counted
                 mu_sh=2.0,           # weight of the radial wrist-centre bias (task rows weigh 1)
                 sh_w1=1.0,           # rad/s J1 rate the escape radius is sized for
                 sh_need0=1.0,        # gate opens when |v_lat| / (rho w1) exceeds need0 ...
                 sh_need_w=1.0,       # ... fully open at need0 + need_w
                 sh_demand=0.03,      # m/s lateral wrist-centre demand for a fully open gate
                 sh_kr=4.0,           # 1/s radial gain toward the target radius
                 sh_vr=1.0,           # radial speed cap as a multiple of |v_lat|
                 sh_j1room=0.1,       # rad: escape fades out when J1 has less room than this
                 sh_rfrac=0.5,        # escape off when the command drives the wc toward the axis at >= this x |v_lat|
                 sh_lock=0.01,        # m: beyond this radius the side is the current side (no probe)
                 sh_j1hold=True,      # side J1 room also counts the wrist's orientation hold against J1
                 pr_step=0.10,        # rad probe step (two-sided probe)
                 pr_ret=0.004,        # weighted m: tolerated second-order retreat of a probe
                 pr_sig_e=0.06,       # weighted sigma below which a mode counts as near-singular
                 pr_sig_tol=0.02,     # probe side rejected if any near-singular sigma slope < -tol
                 pr_eps=0.01,         # rad, step for that slope
                 # ---- [MERGE] trap fix: tangential demand may cross the stretched elbow (trap/qp_dik elbow_gate)
                 elbow_cross=True,    # the keep-out band is a wall only for a radially-outward wrist-centre demand
                 elb_out=0.3,         # cos(radial, wc demand) above which the band (and re-centre) is active
                 # ---- [WRIST TRACK] grafts #3/#4/#5 (see _wrist_swing). All flags default ON;
                 # with all three off, the original _swing_pref runs unchanged.
                 sw_prop=True,        # #3 swing rate proportional to lost demand, stick-ramped
                 sw_branch=True,      # #4 non-local limit-aware J4 branch (+ hysteresis/dwell)
                 sw_couple=True,      # #5 exact arm/wrist coupling for the wrist demand
                 sw_wref=0.5,         # rad/s: exact J4 rate |w_n|/|sin q5| at which the swing is full rate
                 sw_vfull=0.15,       # m/s   full-stick linear speed (stick-magnitude normalisation)
                 sw_wfull=0.5,        # rad/s full-stick angular speed
                 sw_mref=0.4,         # stick fraction at which the swing ramp reaches 1 ([FINAL] was 0.5)
                 sw_pow=3.0,          # ramp = min(1, m/sw_mref)^sw_pow
                 sw_mdecay=2.0,       # 1/s: stick magnitude for the ramp is peak-held, decaying at this rate
                 sw_lead=0.05,        # s: stick-rate lead, m_eff = m + sw_lead * max(dm/dt, 0) (a stick being
                                      #    pushed up is treated as where it is heading; not peak-held)
                 sw_gmix=True,        # n0 pin weight = g5 * max(1 - ramp, base gate) instead of g5
                 sw_hyst_err=0.10,    # rad: other branch must cut the residual by this much to switch
                 sw_hyst_rot=0.35,    # rad: ... or (equal residual) be this much shorter
                 sw_dwell=0.3,        # s: minimum time on a branch before switching
                 sw_s_tie=0.05,       # |sin q5| above which, between equal-residual branches, the one whose
                                      # first-order effect agrees with the demand is preferred (donor s_tie)
                 sw_floor_arm=1e-4,   # arm 3x3 singular values below this are dropped (pinv), not damped
                 sw_acc_on=0.10,      # rad: accumulated lost rotation where the sustained-demand ramp starts
                 sw_acc_full=0.20,    # rad: ... and is complete
                 sw_acc_tau=5.0,      # s: leak time constant of the accumulated lost rotation
                 # --- [hygiene track] graft #2: stop, don't creep, at a pinned joint ---------
                 stop_creep=True,     # a pinned joint that makes the command infeasible -> stop, don't creep
                 stop_generic=False,  # also stop beyond u_stop0 with no joint pinned (costs chatter/shoulder)
                 u_stop0=1.0,         # generic: unwanted/along ratio where the stop ramp starts
                 u_stop1=2.0,         # ... and is complete
                 rho_stop=1e-3,       # residual rho multiplier once fully stopped
                 u_pin0=0.5,          # tighter ramp start while a joint is pinned at a position limit
                 u_pin1=0.65,         # ... and its end
                 pin_tol=0.02,        # rad: a joint this close to its limit, with that bound active, is pinned
                 pin_r0=0.30,         # pinned joint 'responsible' when the unwanted/along ratio it causes (u - u_free)
                 pin_r1=0.45,         #   exceeds pin_r0 (fully at pin_r1)
                 pin_sig=0.01,        # weighted singular value below which a direction counts as lost
                 pin_joints=(0, 1, 2, 3, 4, 5),  # joints whose position limit can trigger the stop
                 pin_probe=True,      # responsibility = u - u(pinned bounds freed) (one extra QP); else reach loss
                 # --- [hygiene track] graft #8: input hygiene ---------------------------------
                 hygiene=True,        # non-finite/absurd twist = release; ramp an out-of-range q back in
                 twist_max=50.0,      # |twist component| above this (m/s, rad/s) is treated as invalid
                 a_oor=8.0,           # rad/s^2 accel/decel of the out-of-range recovery ramp
                 v_oor=1.0,           # rad/s cap of the out-of-range recovery speed
                 oor_margin=0.005,    # rad, recovery target sits this far inside the URDF limit
                 # --- [MERGE] bounded creep before the graft-#2 stop --------------------------
                 creep_budget=True,   # the pinned stop engages only after cb_free of sideways tool motion
                 cb_free=0.010,       # m-eq (weighted: m + 0.25 rad) of sideways motion allowed per blocked push
                 cb_w=0.004,          # ... the stop then ramps in over this much more
                 cb_tau=2.0,          # s: the used budget leaks back at this time constant while not blocked
                 # --- [FINAL] verifier fixes (flags default ON except the two measured-and-rejected options
                 #     stop_ss / bu_tau_s; with every flag off, stop_fall=0 and sw_mref=0.5 == merged m2) ----
                 cont_reset=True,     # reset(q0) at the solver's own last output (node hold + reset) is a
                 cont_tol=0.02,       #   CONTINUATION: long-memory state (creep budget, lost-rotation integral,
                                      #   elbow branch side) is kept instead of re-latched; rad tolerance
                 cb_persist=True,     # creep budget is NOT refilled by a release: it leaks (cb_tau) and is
                                      #   re-issued only when a different joint/side becomes the pin
                 stop_ss=False,       # OPTION (off): stop decision from an accel-box-free solve; kills the
                                      #   period-2 loop too but stops more often (boot sessions stuck .072 vs .054)
                 stop_fall=0.10,      # s: the stop gate rises at once but falls at most dt/stop_fall per tick
                 stop_latch=0.10,     # s: ... and only after it has been below its held value this long
                 bu_tau_s=0.0,        # OPTION (off): s, low-pass of the boot stall signal (cost boot seeds 515/517)
                 elb_strict=True,     # elbow crossing only where it is the sole way out: translation demand
                                      #   with J1 or J2 at a limit; capped J3 rate; braked re-arm; hysteresis
                 elb_out_off=0.15,    # cos below which an armed band switches off (on again above elb_out)
                 elb_pin_tol=0.05,    # rad: J1/J2 this close to a limit counts as pinned for the crossing
                 v_cross=0.3,         # rad/s: J3 rate cap toward / through q3* while crossing is allowed
                 elb_wall=0.01,       # rad: band gated off without a crossing case -> wall this far before q3*
                 a_rearm=20.0,        # rad/s^2: J3 braking when the band re-arms in front of a moving J3
                 bu_strict=True,      # boot unfold only in the true corner (J2 AND J3 near the stowed limits),
                 bu_mref=0.3,         #   pull rate scaled by stick fraction / bu_mref (<= 1),
                 bu_cmin_rot=0.05,    #   rotation-only command: pull only when along the command (cos >= this)
                 bu_sh_off=True,      #   and the shoulder escape is faded out while the unfold is active;
                 bu_budget=0.05,      #   m-eq of sideways tool motion the unfold may spend before it fades out
                 bu_bw=0.03,          #   ... over this much more
                 bu_btau=3.0,         #   s: leak time constant of that budget while not unfolding
                 bu_kprog=1.0,        #   sideways motion is charged net of bu_kprog x the progress made with it
                 sw_pin_band=True,    # n0 small-stick pin only where the wrist is really singular:
                 sw_pin_on=0.05,      #   full pin for |q5| <= sw_pin_on,
                 sw_pin_w=0.05,       #   none beyond sw_pin_on + sw_pin_w (the swing band g5 is unchanged)
                 sw_acc_cap=True,     # sustained-demand swing rate capped by the stick fraction (m / sw_acc_mref)
                 sw_acc_mref=0.5,     #   so a 10 % stick never swings J4 at full speed; the lost-rotation
                                      #   integral leaks while released and survives a continuation reset
                 sw_gate_rise=0.05,   # s: the J4/J6 (n0) cost weight may rise 0 -> 1 no faster than this (0 = off);
                                      #   a one-tick 0 -> 1 jump at a stick reversal gave a 4-tick J1 zig-zag
                 ):
        self.kin, self.dt = kin, dt
        self.fk = _FastKin(kin)
        self.Wm = np.array([1, 1, 1, L, L, L], float)
        self.Wp = self.Wm * np.array([w_lin] * 3 + [w_ang] * 3, float)
        self.rho_l, self.rho_a = rho_l, rho_a
        self.sigma0, self.lam_max, self.mu = sigma0, lam_max, mu
        self.vmax = kin.vmax * vmax_frac
        self.amax, self.a_lim = amax, a_lim
        self.lo = kin.lower + lim_margin
        self.hi = kin.upper - lim_margin
        self.elbow_q3, self.elbow_margin, self.a_elb = elbow_q3, elbow_margin, a_elb
        self.k_fb, self.leash_p, self.leash_r = k_fb, leash_p, leash_r
        self.beta_ref = beta_ref
        self.swing, self.mu_sw, self.k_sw, self.v_sw = swing, mu_sw, k_sw, v_sw
        self.need0, self.need_w, self.sw_vcap = need0, need_w, sw_vcap
        self.sw_margin, self.sw_demand = sw_margin, sw_demand
        self.q5_on, self.q5_w = q5_on, q5_w
        self.adapt, self.u0, self.u1, self.rho_lo, self.u_pow = adapt, u0, u1, rho_lo, u_pow
        self.neo, self.neo_si, self.neo_ss, self.neo_xi = neo, neo_si, neo_ss, neo_xi
        # [hygiene track]
        self.stop_creep, self.u_stop0, self.u_stop1, self.rho_stop = stop_creep, u_stop0, u_stop1, rho_stop
        self.u_pin0, self.u_pin1, self.pin_tol = u_pin0, u_pin1, pin_tol
        self.stop_generic, self.pin_r0, self.pin_r1, self.pin_sig = stop_generic, pin_r0, pin_r1, pin_sig
        self.pin_joints = tuple(int(i) for i in pin_joints)
        self.pin_probe = pin_probe
        self.hygiene, self.twist_max = hygiene, twist_max
        self.a_oor, self.v_oor, self.oor_margin = a_oor, v_oor, oor_margin
        self.creep_budget, self.cb_free, self.cb_w, self.cb_tau = creep_budget, cb_free, cb_w, cb_tau   # [MERGE]
        # graft #7 (boot) params
        self.boot_unfold, self.bu_band, self.bu_s_on, self.bu_s_w = boot_unfold, bu_band, bu_s_on, bu_s_w
        self.bu_w, self.bu_v, self.bu_k, self.bu_off2, self.bu_off3 = bu_w, bu_v, bu_k, bu_off2, bu_off3
        self.bu_cmin, self.bu_cw, self.bu_rise, self.bu_fall = bu_cmin, bu_cw, bu_rise, bu_fall
        self.bu_relax, self.bu_ang = bu_relax, bu_ang
        # [WRIST TRACK] params
        self.sw_prop, self.sw_branch, self.sw_couple = sw_prop, sw_branch, sw_couple
        self.sw_wref, self.sw_vfull, self.sw_wfull = sw_wref, sw_vfull, sw_wfull
        self.sw_mref, self.sw_pow, self.sw_mdecay = sw_mref, sw_pow, sw_mdecay
        self.sw_hyst_err, self.sw_hyst_rot = sw_hyst_err, sw_hyst_rot
        self.sw_dwell_n = int(round(sw_dwell / dt))
        self.sw_s_tie = sw_s_tie
        self.sw_lead, self.sw_gmix = sw_lead, sw_gmix
        self.sw_floor_arm = sw_floor_arm
        self.sw_acc_on, self.sw_acc_full, self.sw_acc_tau = sw_acc_on, sw_acc_full, sw_acc_tau
        self.n0 = np.array([0, 0, 0, 1, 0, -1], float) / math.sqrt(2.0)
        self.C = np.vstack([np.eye(8), -np.eye(8)])
        # [ELBOW TRACK] elbow / shoulder parameters
        self.elbow_probe, self.elbow_tie = elbow_probe, elbow_tie
        self.elbow_recentre, self.v_rc, self.k_rc, self.a_rc = elbow_recentre, v_rc, k_rc, a_rc
        self.sh_escape, self.mu_sh, self.sh_w1, self.sh_rot = sh_escape, mu_sh, sh_w1, sh_rot
        self.sh_need0, self.sh_need_w, self.sh_demand = sh_need0, sh_need_w, sh_demand
        self.sh_kr, self.sh_vr, self.sh_lock, self.sh_j1room = sh_kr, sh_vr, sh_lock, sh_j1room
        self.sh_rfrac, self.sh_j1hold = sh_rfrac, sh_j1hold
        self.pr_step, self.pr_ret, self.pr_sig_e = pr_step, pr_ret, pr_sig_e
        self.pr_sig_tol, self.pr_eps = pr_sig_tol, pr_eps
        self.elbow_cross, self.elb_out, self._elbow_on = elbow_cross, elb_out, True   # [MERGE]
        # [FINAL] verifier-fix parameters
        self.cont_reset, self.cont_tol, self.cb_persist = cont_reset, cont_tol, cb_persist
        self.stop_ss, self.stop_fall, self.bu_tau_s = stop_ss, stop_fall, bu_tau_s
        self.stop_latch_n = int(round(stop_latch / dt))
        self.elb_strict, self.elb_out_off, self.elb_pin_tol = elb_strict, elb_out_off, elb_pin_tol
        self.v_cross, self.a_rearm, self.elb_wall, self._elb_cross = v_cross, a_rearm, elb_wall, False
        self.bu_strict, self.bu_mref, self.bu_cmin_rot, self.bu_sh_off = bu_strict, bu_mref, bu_cmin_rot, bu_sh_off
        self.bu_budget, self.bu_bw, self.bu_btau, self.bu_kprog = bu_budget, bu_bw, bu_btau, bu_kprog
        self.bu_acc = 0.0
        self.sw_pin_band, self.sw_pin_on, self.sw_pin_w = sw_pin_band, sw_pin_on, sw_pin_w
        self.sw_acc_cap, self.sw_acc_mref, self.sw_gate_rise, self._sw_gate = sw_acc_cap, sw_acc_mref, sw_gate_rise, 0.0
        self._stepped = False
        if elbow_urdf:
            self.elbow_q3 = self._stretch_angle()
        self._cmd_active = False
        self.reset(np.zeros(6))

    # ------------------------------------------------------------------
    def reset(self, q0):
        q0 = np.asarray(q0, float).reshape(6)
        if self.hygiene and not np.all(np.isfinite(q0)):     # [hygiene] never latch a NaN pose
            q0 = np.where(np.isfinite(q0), q0, 0.0)
            q0 = np.clip(q0, self.kin.lower, self.kin.upper)
        # [FINAL] hook: continuation reset (the node holds, then resets at the pose it last commanded)
        cont = self._is_continuation(q0)
        keep = (self.sw_acc, self.cb_acc, self.cb_key, self.elbow_side, self.bu_acc) if cont else None
        R, pe, _, _ = self.fk.frames(q0)
        self.p_ref, self.R_ref = pe.copy(), R.copy()
        self.sh_side = 0.0           # [ELBOW TRACK] latched radial escape side (+/-1, 0 = none)
        self._elbow_pending = bool(self.elbow_probe and abs(q0[2] - self.elbow_q3) < self.elbow_tie)
        self.qd_prev = np.zeros(6)
        self.sw_dir = 0.0
        self.sw_d, self.sw_held = 0, 0      # [WRIST TRACK] chosen J4 branch (+1/-1/0), ticks held
        self._sw_gate = 0.0                 # [FINAL] rate-limited n0 weight
        self.sw_acc = 0.0                   # [WRIST TRACK] leaky integral of the lost rotation (rad)
        self.sw_m = 0.0                     # [WRIST TRACK] peak-held stick magnitude
        self.sw_mraw = 0.0                  # [WRIST TRACK] previous raw stick magnitude (for the lead)
        self.bu_lvl, self.bu_sprev = 0.0, 1.0      # graft #7 state
        self.bu_acc = 0.0                          # [FINAL] unfold side-motion budget used (m-eq)
        self.cb_acc, self._g_stop = 0.0, 0.0       # [MERGE] creep budget used (m-eq), this tick's stop gate
        self.elbow_side = 1.0 if q0[2] > self.elbow_q3 else -1.0
        # [hygiene] diagnostics live in self.diag (fixed-size dict, overwritten every tick);
        # self.info is the public method info(). Do NOT assign self.info = ... anywhere.
        self.diag = {}
        self.q_last = q0.copy()
        self.cb_key = frozenset()                  # [FINAL] pin(s) the creep budget was spent on
        self._g_hold, self._g_low = 0.0, 0         # [FINAL] latched / rate-limited stop gate
        if keep is not None:                       # [FINAL] continuation: keep the long-memory state
            self.sw_acc, self.cb_acc, self.cb_key, self.elbow_side, self.bu_acc = keep
            self._elbow_pending = False

    def _is_continuation(self, q0):
        """[FINAL] True when reset() is called at (within cont_tol of) the solver's own last output after
        it has been stepped: the node's hold + reset(q), or a clamp resync. Not for a fresh start."""
        if not (self.cont_reset and self._stepped and np.all(np.isfinite(q0))):
            return False
        ql = getattr(self, 'q_last', None)
        return ql is not None and float(np.max(np.abs(q0 - ql))) <= self.cont_tol

    # ------------------------------------------------------------------
    def _vlim(self, d, a):
        """Max speed toward a wall d rad away so that braking at a stops at the wall (discrete)."""
        if d <= 0.0:
            return 0.0
        h = a * self.dt
        return h * (math.sqrt(0.25 + 2.0 * d / (h * self.dt)) - 0.5)

    def _bounds(self, q):
        vm, dt = self.vmax, self.dt
        lb, ub = -vm.copy(), vm.copy()
        for i in range(6):
            ub[i] = min(ub[i], self._vlim(self.hi[i] - q[i], self.a_lim))
            lb[i] = max(lb[i], -self._vlim(q[i] - self.lo[i], self.a_lim))
        # elbow stretch keep-out band (boundary singularity treated like a joint limit)
        if self.elbow_cross:                         # [MERGE] hook: gated band (see _elbow_cross_gate)
            self._band_gated(q, lb, ub)
        elif self.elbow_side < 0:
            ub[2] = min(ub[2], self._vlim((self.elbow_q3 - self.elbow_margin) - q[2], self.a_elb))
        else:
            lb[2] = max(lb[2], -self._vlim(q[2] - (self.elbow_q3 + self.elbow_margin), self.a_elb))
        if self.elbow_recentre and self._elbow_on:   # [ELBOW TRACK] hook: leave the band if inside
            self._recentre(q, lb, ub)
        if self.stop_ss:                             # [FINAL] hook: accel-free bounds for the stop decision
            ub_na = np.minimum(ub, (self.kin.upper - q) / dt)
            self._lbub_na = (np.minimum(np.maximum(lb, (self.kin.lower - q) / dt), ub_na), ub_na)
        # acceleration box (lowest priority)
        alo, ahi = self.qd_prev - self.amax * dt, self.qd_prev + self.amax * dt
        lb2, ub2 = np.maximum(lb, alo), np.minimum(ub, ahi)
        for i in np.where(lb2 > ub2)[0]:
            v = min(max(self.qd_prev[i], lb[i]), ub[i])
            lb2[i] = ub2[i] = v
        # hard guard: never step past a URDF limit
        if self.hygiene:                                   # [hygiene] hook: ramp an out-of-range q back in
            return self._oor_guard(q, lb2, ub2)
        lb2 = np.maximum(lb2, (self.kin.lower - q) / dt)
        ub2 = np.minimum(ub2, (self.kin.upper - q) / dt)
        lb2 = np.minimum(lb2, ub2)
        return lb2, ub2

    # ------------------------------------------------------------------
    # [hygiene track] graft #8: out-of-range input q
    # ------------------------------------------------------------------
    def _oor_guard(self, q, lb2, ub2):
        """Hard URDF guard that tolerates an input q outside the limits (resync, bad q0).

        Inside the limits it is the original guard (limit - q)/dt. A joint outside is never
        moved further out, and is driven back in on a braking profile (accel a_oor, speed
        <= v_oor) toward a target oor_margin inside the limit: never clipped in one tick."""
        dt, lo_h, hi_h = self.dt, self.kin.lower, self.kin.upper
        lb_in, ub_in = lb2, ub2                           # velocity/damper/accel box (already <= 0 outward)
        lb2 = np.maximum(lb2, (lo_h - q) / dt)
        ub2 = np.minimum(ub2, (hi_h - q) / dt)
        for i in np.where((q > hi_h + 1e-9) | (q < lo_h - 1e-9))[0]:
            sg = 1.0 if q[i] > hi_h[i] else -1.0          # +1: above upper, must move down
            d = (q[i] - (hi_h[i] - self.oor_margin)) if sg > 0 else ((lo_h[i] + self.oor_margin) - q[i])
            v_in = min(self.v_oor, self._vlim(d, self.a_oor),
                       max(0.0, -sg * self.qd_prev[i]) + self.a_oor * dt)
            if sg > 0:                                    # replaces the one-tick snap (hi - q)/dt
                ub2[i] = min(ub_in[i], 0.0, -v_in)
                lb2[i] = lb_in[i]
            else:
                lb2[i] = max(lb_in[i], 0.0, v_in)
                ub2[i] = ub_in[i]
        lb2 = np.minimum(lb2, ub2)
        return lb2, ub2

    # ------------------------------------------------------------------
    def _swing_pref(self, q, z, pj, pe, J, xd):
        """Gated preferred J4/J6 counter-rotation rate r (qd4 = r, qd6 = -r) that turns
        the J5 axis toward the wrist angular velocity the (near-)straight wrist cannot make."""
        # Decoupled demand: the arm (J1..J3) must move the wrist centre, the wrist supplies
        # whatever angular velocity the arm does not. (Solving both jointly would let a
        # singular ARM push its translation onto wrist rotation and trigger false swings.)
        wc = pj[4]
        v_wc = xd[:3] - np.cross(xd[3:], pe - wc)
        Ja = np.cross(z[:3], wc - pj[:3]).T          # 3x3 arm Jacobian at the wrist centre
        qa = Ja.T @ np.linalg.solve(Ja @ Ja.T + 1e-4 * np.eye(3), v_wc)
        ww = xd[3:] - J[3:, :3] @ qa                  # angular velocity the wrist must supply
        a4, a5 = z[3], z[4]
        nn = np.cross(a4, a5)
        nn /= max(np.linalg.norm(nn), 1e-9)
        al, be = float(ww @ a5), float(ww @ nn)
        mag = math.hypot(al, be)
        s5 = abs(math.sin(q[4]))
        need = abs(be) / (max(s5, 1e-4) * self.sw_vcap)
        g5 = 1.0 - _smooth((abs(q[4]) - self.q5_on) / self.q5_w)
        gate = _smooth((need - self.need0) / self.need_w) * _smooth(mag / self.sw_demand) * g5
        if gate <= 0.0:
            self.sw_dir = 0.0
            return 0.0, 0.0, need
        # first-order effect of the counter-rotation on the weighted demand
        f1 = float((self.Wm * (J[:, 3] - J[:, 5])) @ (self.Wm * xd))
        d1 = math.atan2(be, al)
        d2 = d1 - math.pi if d1 > 0 else d1 + math.pi
        m = self.sw_margin
        dmin = max(self.lo[3] + m - q[3], q[5] - (self.hi[5] - m))
        dmax = min(self.hi[3] - m - q[3], q[5] - (self.lo[5] + m))
        best, bscore = 0.0, -np.inf
        for dd, j5dir in ((d1, 1.0), (d2, -1.0)):
            dc = min(max(dd, dmin), dmax) if dmin <= dmax else 0.0
            score = math.cos(dd - dc) - 0.05 * abs(dc)
            room5 = (self.hi[4] - q[4]) if j5dir > 0 else (q[4] - self.lo[4])
            score -= 0.3 * max(0.0, 0.5 - room5)
            if self.sw_dir != 0.0 and dc * self.sw_dir > 0:
                score += 0.15                      # hysteresis: keep the chosen side
            elif dc * f1 > 0:
                score += 0.05                      # agree with first-order effect
            if score > bscore:
                best, bscore = dc, score
        r = max(-self.v_sw, min(self.v_sw, self.k_sw * best))
        self.sw_dir = math.copysign(1.0, best) if abs(best) > 1e-3 else 0.0
        return r, gate, need

    # ------------------------------------------------------------------
    # [WRIST TRACK] grafts #3 (rate ~ lost demand), #4 (non-local J4 branch), #5 (exact coupling)
    # ------------------------------------------------------------------
    def _wrist_demand(self, z, pj, pe, xd):
        """Wrist angular-velocity demand split on (a5, n = a4 x a5).

        #5 exact coupling: the arm (J1..J3) moves the wrist centre for the angular velocity the
        wrist can actually ACHIEVE (w - beta n), so the lost component never drags the arm along:
            qa = Ja^+ (v - (w - beta n) x r),  beta = (w - Jwa qa) . n   (scalar fixed point, closed form)
        Ja^+ is an SVD pseudo-inverse with modes below sw_floor_arm dropped (no Tikhonov damping)."""
        wc = pj[4]
        r = pe - wc
        v, w = xd[:3], xd[3:]
        Ja = np.cross(z[:3], wc - pj[:3]).T
        Jwa = z[:3].T
        a4, a5 = z[3], z[4]
        n = np.cross(a4, a5)
        n /= max(np.linalg.norm(n), 1e-9)
        if not self.sw_couple:                      # original damped 3x3
            qa = Ja.T @ np.linalg.solve(Ja @ Ja.T + 1e-4 * np.eye(3), v - np.cross(w, r))
            ww = w - Jwa @ qa
            return float(ww @ a5), float(ww @ n), n
        U, S, Vt = np.linalg.svd(Ja)
        inv = np.where(S > self.sw_floor_arm, 1.0 / np.maximum(S, 1e-300), 0.0)
        P = (Vt.T * inv) @ U.T
        qa0 = P @ (v - np.cross(w, r))
        gq = P @ np.cross(n, r)
        b0 = float((w - Jwa @ qa0) @ n)
        den = 1.0 + float(n @ (Jwa @ gq))
        beta = b0 / den if abs(den) > 0.2 else b0
        ww = w - Jwa @ (qa0 + beta * gq)
        return float(ww @ a5), beta, n

    def _branch_plan(self, q, al, be, c, fo):
        """#4: J4 rotation that aligns a5 with the demanded tilt line (mod pi) -- the exact
        spherical-wrist subproblem (a5 turns about a4 under J4; J6 = -dJ4/cos q5 keeps the tool) --
        for d = +1 / -1, and the fraction t of it that fits BOTH the J4 and J6 limits.
        Pick: smallest residual, then (only if |sin q5| >= sw_s_tie) the branch whose first-order
        effect fo = sign of the J4/J6 counter-rotation that helps the demand agrees, then smaller
        rotation, then +1. Hysteresis + minimum dwell before leaving the current branch."""
        dp = math.atan2(be, al) % math.pi
        m = self.sw_margin
        lo4, hi4, lo6, hi6 = self.lo[3] + m, self.hi[3] - m, self.lo[5] + m, self.hi[5] - m
        cc = c if abs(c) > 0.3 else math.copysign(0.3, c)
        cands = []
        for d, delta in ((1, dp), (-1, dp - math.pi)):
            t = 1.0
            if abs(delta) > 1e-9:
                q4t = q[3] + delta
                if q4t > hi4:
                    t = min(t, max(hi4 - q[3], 0.0) / delta)
                if q4t < lo4:
                    t = min(t, max(q[3] - lo4, 0.0) / -delta)
                d6 = -delta / cc
                q6t = q[5] + d6
                if q6t > hi6:
                    t = min(t, max(hi6 - q[5], 0.0) / d6)
                if q6t < lo6:
                    t = min(t, max(q[5] - lo6, 0.0) / -d6)
            t = max(t, 0.0)
            cands.append((d, delta, t, abs(delta) * (1.0 - t)))
        best = min(cands, key=lambda k: (round(k[3], 3), 0 if fo == 0 or k[0] == fo else 1,
                                         round(abs(k[1]), 3), -k[0]))
        if self.sw_d != 0 and best[0] != self.sw_d:
            cur = cands[0] if cands[0][0] == self.sw_d else cands[1]
            better = (cur[3] - best[3] > self.sw_hyst_err) or \
                (abs(cur[3] - best[3]) <= self.sw_hyst_err and abs(cur[1]) - abs(best[1]) > self.sw_hyst_rot)
            if not (better and self.sw_held >= self.sw_dwell_n):
                best = cur
        if best[0] != self.sw_d:
            self.sw_d, self.sw_held = best[0], 0
        else:
            self.sw_held += 1
        return best[1], best[2]

    def _branch_base(self, q, al, be, f1):
        """Original local branch scoring (used when sw_branch=False). Returns (delta, t=1)."""
        d1 = math.atan2(be, al)
        d2 = d1 - math.pi if d1 > 0 else d1 + math.pi
        m = self.sw_margin
        dmin = max(self.lo[3] + m - q[3], q[5] - (self.hi[5] - m))
        dmax = min(self.hi[3] - m - q[3], q[5] - (self.lo[5] + m))
        best, bscore = 0.0, -np.inf
        for dd, j5dir in ((d1, 1.0), (d2, -1.0)):
            dc = min(max(dd, dmin), dmax) if dmin <= dmax else 0.0
            score = math.cos(dd - dc) - 0.05 * abs(dc)
            room5 = (self.hi[4] - q[4]) if j5dir > 0 else (q[4] - self.lo[4])
            score -= 0.3 * max(0.0, 0.5 - room5)
            if self.sw_dir != 0.0 and dc * self.sw_dir > 0:
                score += 0.15
            elif dc * f1 > 0:
                score += 0.05
            if score > bscore:
                best, bscore = dc, score
        self.sw_dir = math.copysign(1.0, best) if abs(best) > 1e-3 else 0.0
        return best, 1.0

    def _wrist_swing(self, q, z, pj, pe, J, xd, v):
        """Replacement for _swing_pref: returns (r, weight gate, need) for the n0 soft cost.

        #3: r = d * min(v_sw, k_sw |delta_rem|) * clip(|w_n| / (|sin q5| w_ref), 0, 1) * ramp(stick),
            ramp = min(1, m / sw_mref)^sw_pow, m = stick magnitude. No floor: the rate goes to 0 with
            the lost demand and with the stick. The cost weight is mu_sw * g5 (q5 proximity only), so
            within the near-singular band the J4/J6 null rate is set by r and the QP cannot whip the
            wrist through the weak first-order counter-rotation (8/|sin q5| rad per m-eq) either."""
        # stick magnitude for the ramp: peak-held (a reversal keeps the swing going) plus a rate lead
        # (a stick being pushed up counts as where it is heading; the lead is not peak-held)
        mr = max(math.sqrt(float(v[:3] @ v[:3])) / self.sw_vfull, math.sqrt(float(v[3:] @ v[3:])) / self.sw_wfull)
        self.sw_m = max(mr, self.sw_m - self.sw_mdecay * self.dt)
        self._stick_m = max(self.sw_m, mr + self.sw_lead * max(mr - self.sw_mraw, 0.0) / self.dt)
        self.sw_mraw = mr
        g5 = 1.0 - _smooth((abs(q[4]) - self.q5_on) / self.q5_w)
        al, be, n = self._wrist_demand(z, pj, pe, xd)
        s5 = abs(math.sin(q[4]))
        if g5 <= 0.0:
            self.sw_acc *= 1.0 - self.dt / self.sw_acc_tau
            return 0.0, 0.0, 0.0
        if self.sw_prop:    # leaky integral of the rotation the straight wrist cannot make
            lost = abs(be) * min(1.0, abs(be) / (max(s5, 1e-4) * self.sw_wref)) * g5
            self.sw_acc += self.dt * (lost - self.sw_acc / self.sw_acc_tau)
        mag = math.hypot(al, be)
        if self.sw_prop:
            need = abs(be) / (max(s5, 1e-4) * self.sw_wref)
            ramp = min(1.0, self._stick_m / self.sw_mref) ** self.sw_pow
            # sustained demand: once the operator has asked for > sw_acc_on rad of rotation the wrist
            # cannot make, reconfigure regardless of how small the stick is
            racc = _smooth((self.sw_acc - self.sw_acc_on) / (self.sw_acc_full - self.sw_acc_on))
            if self.sw_acc_cap:   # [FINAL] the sustained-demand swing runs at a stick-proportional rate
                racc *= min(1.0, self._stick_m / max(self.sw_acc_mref, 1e-9))
            ramp = max(ramp, racc)
            gate = g5
            if self.sw_gmix:
                # the n0 rate is pinned to r only as far as the stick is small (1 - ramp): a big stick gets
                # the base gate, so the QP may still use J4/J6 counter-rotation as a first-order
                # substitute (e.g. for a pinned J1) where the decoupled demand sees no lost rotation
                gb = _smooth((need - self.need0) / self.need_w) * _smooth(mag / self.sw_demand)
                gp = 1.0
                if self.sw_pin_band:   # [FINAL] pin only where the wrist is really singular (|q5| small);
                    gp = 1.0 - _smooth((abs(q[4]) - self.sw_pin_on) / max(self.sw_pin_w, 1e-9))
                    # the big-stick gate uses the base 'need' (first-order J4 rate beyond sw_vcap): where
                    # the plain Jacobian motion fits the joint speed, the QP keeps it (base behaviour)
                    gb = _smooth((abs(be) / (max(s5, 1e-4) * self.sw_vcap) - self.need0) / self.need_w) * \
                        _smooth(mag / self.sw_demand)
                gate = g5 * max((1.0 - ramp) * gp, gb)
                if gate <= 0.0:
                    return 0.0, 0.0, need
        else:
            need = abs(be) / (max(s5, 1e-4) * self.sw_vcap)
            gate = _smooth((need - self.need0) / self.need_w) * _smooth(mag / self.sw_demand) * g5
            if gate <= 0.0:
                self.sw_dir = 0.0
                return 0.0, 0.0, need
        if mag < 1e-9:
            return 0.0, gate, need
        f1 = float((self.Wm * (J[:, 3] - J[:, 5])) @ (self.Wm * xd))
        if self.sw_branch:
            fo = (1 if f1 > 0 else -1) if (s5 >= self.sw_s_tie and abs(f1) > 1e-12) else 0
            delta, t = self._branch_plan(q, al, be, float(z[5] @ z[3]), fo)
        else:
            delta, t = self._branch_base(q, al, be, f1)
        rem = abs(delta) * t
        if self.sw_prop:
            rate = min(self.v_sw, self.k_sw * rem) * min(1.0, need) * ramp
        else:
            rate = min(self.v_sw, self.k_sw * rem)
        return math.copysign(rate, delta), gate, need

    # ------------------------------------------------------------------
    def _neo_rows(self, q, S, U, Vt):
        """Linearised sigma_min damper: dsigma/dq . qd >= -xi (sigma - ss)/(si - ss)."""
        rows, rhs = [], []
        smin = S[-1]
        if smin >= self.neo_si:
            return rows, rhs
        eps = 1e-6
        grad = np.empty(6)
        for i in range(6):
            qq = q.copy()
            qq[i] += eps
            R, pe, z, pj = self.fk.frames(qq)
            Jw = self.fk.jac(pe, z, pj) * self.Wm[:, None]
            grad[i] = (np.linalg.svd(Jw, compute_uv=False)[-1] - smin) / eps
        row = np.zeros(8)
        row[:6] = grad
        rows.append(row)
        rhs.append(-self.neo_xi * (smin - self.neo_ss) / (self.neo_si - self.neo_ss))
        return rows, rhs

    # ------------------------------------------------------------------
    def _bu_trans(self, v):
        """[FINAL] translation-dominant stick (in stick fractions)."""
        return math.sqrt(float(v[:3] @ v[:3])) / self.sw_vfull >= math.sqrt(float(v[3:] @ v[3:])) / self.sw_wfull

    def _unfold_terms(self, q, J, v, released):
        """Graft #7, boot-corner unfold. Returns (hdiag[6], gadd[6], level) for a low-weight posture
        cost  0.5 w_j (qd_j - r_j)^2  on J2/J3 that pulls them off the stowed corner limits (J2 upper,
        J3 lower) while the stick is active and the previous tick's QP had to slow the command down
        (min commanded-group slack scale small). Each joint's pull is scaled by how well its unfold
        direction agrees with the command (first-order along-cosine), so it never fights the stick
        outright. The level is rate-limited (rise bu_rise, fall bu_fall) to avoid on/off chatter."""
        if released:
            self.bu_lvl = 0.0
            return None
        b = self.bu_band
        c2 = 1.0 - _smooth((self.hi[1] - q[1]) / b)
        c3 = 1.0 - _smooth((q[2] - self.lo[2]) / b)
        stall = 1.0 - _smooth((self.bu_sprev - self.bu_s_on) / max(self.bu_s_w, 1e-9))
        tgt = max(c2, c3) * stall
        if self.bu_strict and not self._bu_trans(v):
            # [FINAL] for a rotation-dominant stick the corner is J2 AND J3 near their stowed limits: J2 near its
            # upper limit with an open elbow (or a folded elbow with J2 far down) is not the stowed corner, and
            # pulling J2/J3 there only translates the tool (verifier: 10-61 mm unasked translation).
            # AND-factor: full while both are within bu_band of the corner, zero once either is 2 bu_band away.
            # (A translation-dominant stick keeps the single-joint corner: J2 or J3 pinned on its limit
            # stalls exactly the motion the unfold restores.)
            a2 = 1.0 - _smooth((self.hi[1] - q[1] - b) / b)
            a3 = 1.0 - _smooth((q[2] - self.lo[2] - b) / b)
            tgt *= min(a2, a3)
        rate = self.dt / (self.bu_rise if tgt > self.bu_lvl else self.bu_fall)
        self.bu_lvl += max(-rate, min(rate, tgt - self.bu_lvl))
        lvl = self.bu_lvl
        if self.bu_strict and self.bu_budget > 0.0:
            # [FINAL] bounded unfold: the posture pull and the unwanted-ratio relaxation fade out once the
            # sideways tool motion spent while unfolding exceeds bu_budget (m-eq); it leaks back (bu_btau)
            lvl *= 1.0 - _smooth((self.bu_acc - self.bu_budget) / max(self.bu_bw, 1e-9))
        if lvl <= 1e-6:
            return None
        wv = self.Wm * v
        nv = math.sqrt(float(wv @ wv))
        cmin, kv = self.bu_cmin, 1.0
        if self.bu_strict:
            # [FINAL] pull rate scaled by the stick fraction; a rotation-only stick needs a positive cosine
            m = max(math.sqrt(float(v[:3] @ v[:3])) / self.sw_vfull, math.sqrt(float(v[3:] @ v[3:])) / self.sw_wfull)
            kv = min(1.0, m / max(self.bu_mref, 1e-9))
            if float(v[:3] @ v[:3]) < 1e-12:
                cmin = max(cmin, self.bu_cmin_rot)
        hd, gd = np.zeros(6), np.zeros(6)
        for j, cj, r in ((1, c2, max(-self.bu_v, min(0.0, self.bu_k * ((self.hi[1] - self.bu_off2) - q[1])))),
                         (2, c3, min(self.bu_v, max(0.0, self.bu_k * ((self.lo[2] + self.bu_off3) - q[2]))))):
            if cj <= 0.0 or r == 0.0:
                continue
            col = self.Wm * J[:, j] * math.copysign(1.0, r)
            r *= kv                                   # [FINAL] bu_strict stick scaling (after the sign)
            cos = float(col @ wv) / max(nv * math.sqrt(float(col @ col)), 1e-12)
            fa = _smooth((cos - cmin) / max(self.bu_cw, 1e-9))
            w = self.bu_w * lvl * fa
            hd[j] += w
            gd[j] -= w * r
        return hd, gd, lvl

    # ------------------------------------------------------------------
    @staticmethod
    def _unwanted_ratio(a, wl, wa):
        """|motion in directions the stick did not ask for| / |progress along what it asked|.
        Dropping a commanded group (e.g. roll blocked, lift continues) is NOT unwanted motion."""
        along, unw2 = 0.0, 0.0
        for sl, w in ((slice(0, 3), wl), (slice(3, 6), wa)):
            ag = a[sl]
            nw = math.sqrt(float(w @ w))
            if nw > 1e-9:
                c = float(ag @ w) / nw
                along += max(c, 0.0)
                unw2 += float(ag @ ag) - c * c + min(c, 0.0) ** 2
            else:
                unw2 += float(ag @ ag)
        return math.sqrt(max(unw2, 0.0)) / max(along, 1e-6)

    # ------------------------------------------------------------------
    # [ELBOW TRACK, graft #6] elbow branch safety + shoulder escape
    # ------------------------------------------------------------------
    def _elbow_cross_gate(self, q, z, pj, pe, xd, released, stick=None):
        """[MERGE] trap fix (trap/qp_dik elbow_gate, strict trap 1175). The stretched elbow loses only
        RADIAL wrist-centre motion; a tangential or inward demand can be served straight through q3*.
        The band is therefore a wall only while the stick pushes the wrist centre outward
        (cos > elb_out) or the stick is released; the branch side follows q3 outside the band."""
        if abs(q[2] - self.elbow_q3) >= self.elbow_margin and not self._elbow_pending:
            self.elbow_side = 1.0 if q[2] > self.elbow_q3 else -1.0
        was_on = self._elbow_on
        self._elbow_on, self._elb_cross = True, False
        if released:
            return
        wc = pj[4]
        v_wc = xd[:3] - np.cross(xd[3:], pe - wc)
        rv = wc - pj[1]
        rv = rv - float(rv @ z[1]) * z[1]
        nr, nv = float(np.linalg.norm(rv)), float(np.linalg.norm(v_wc))
        if nv > 1e-6 and nr > 1e-6:
            cos = float(rv @ v_wc) / (nr * nv)
            if not self.elb_strict:
                self._elbow_on = cos > self.elb_out
                return
            # [FINAL] crossing only where nothing else can serve the stick: hysteresis on the radial
            # cosine, a translation (not rotation-lever) demand, and J1 or J2 at a position limit
            # (the trap-1175 situation). Everything else keeps the near branch canonical.
            self._elbow_on = cos > (self.elb_out_off if was_on else self.elb_out)
            if not self._elbow_on and stick is not None:
                vt = float(np.linalg.norm(stick[:3]))
                vr = float(np.linalg.norm(np.cross(stick[3:], pe - wc)))
                pinned = any(min(self.hi[i] - q[i], q[i] - self.lo[i]) < self.elb_pin_tol for i in (0, 1))
                self._elb_cross = vt > 1e-4 and vt >= vr and pinned

    def _band_gated(self, q, lb, ub):
        """[MERGE] the keep-out band of _bounds, skipped while _elbow_on is False. Re-armed inside
        the band (stick released or turned outward mid-crossing), it brakes J3 at a_lim instead of
        stepping its rate to zero.
        [FINAL] elb_strict: gated off, J3 may enter the band but q3* itself stays a wall (elb_wall before
        it, braked at a_elb), so tangential / rotation / inward commands never flip the elbow onto the far
        branch (from the far branch they may return through q3* to the canonical near one, as before). Only
        the trap-1175 case (translation demand with J1 or J2 at a limit) may cross, at <= v_cross. Re-armed
        anywhere (outside the band too), the bound never asks J3 to brake harder than a_rearm, so the
        rate cannot step (verifier: one-tick J3 steps of 30-126 rad/s^2)."""
        if self.elb_strict:
            ab = self.a_rearm * self.dt
            sg = -1.0 if self.elbow_side < 0 else 1.0
            d = ((self.elbow_q3 - self.elbow_margin) - q[2]) if sg < 0 else (q[2] - (self.elbow_q3 + self.elbow_margin))
            v = self._vlim(d, self.a_elb) if d > 0 else 0.0
            if not self._elbow_on:
                if sg > 0:              # far branch: going back through q3* to the canonical near branch is free
                    return
                if self._elb_cross:     # the trap-1175 situation: J3 may cross q3* at no more than v_cross
                    v = max(v, self.v_cross)
                else:                   # tangential / inward: the band may be entered, q3* itself is a wall
                    dw = d + self.elbow_margin - self.elb_wall
                    v = self._vlim(dw, self.a_elb) if dw > 0 else 0.0
            v = max(v, -sg * self.qd_prev[2] - ab)          # braking fallback (never a rate step)
            if sg < 0:
                ub[2] = min(ub[2], v)
            else:
                lb[2] = max(lb[2], -v)
            return
        if not self._elbow_on:
            return
        if self.elbow_side < 0:
            d = (self.elbow_q3 - self.elbow_margin) - q[2]
            v = self._vlim(d, self.a_elb) if d > 0 else max(0.0, self.qd_prev[2] - self.a_lim * self.dt)
            ub[2] = min(ub[2], v)
        else:
            d = q[2] - (self.elbow_q3 + self.elbow_margin)
            v = self._vlim(d, self.a_elb) if d > 0 else max(0.0, -self.qd_prev[2] - self.a_lim * self.dt)
            lb[2] = max(lb[2], -v)

    def _stretch_angle(self):
        """q3* = the J3 angle that maximises |wrist centre - J2 origin| (full stretch), from the
        URDF by golden-section search (independent of q2, checked at a few q2)."""
        def reach(x):
            _, _, _, pj = self.fk.frames(np.array([0.0, -1.0, x, 0.0, 0.0, 0.0]))
            return float(np.linalg.norm(pj[4] - pj[1]))
        a, b = max(self.kin.lower[2], 1.5), self.kin.upper[2]
        gr = (math.sqrt(5.0) - 1.0) / 2.0
        for _ in range(80):
            c, d = b - gr * (b - a), a + gr * (b - a)
            if reach(c) > reach(d):
                b = d
            else:
                a = c
        return 0.5 * (a + b)

    def _recentre_target(self, q):
        """q3 inside the keep-out band (start / resync there): J3 rate that leaves the band
        toward its near edge (away from q3*), ramped from the previous rate; None when outside
        the band or the stick is released (a released stick never moves the arm)."""
        if not self._cmd_active:
            return None
        m = self.elbow_margin
        ramp = self.a_rc * self.dt
        if self.elbow_side < 0:
            pen = q[2] - (self.elbow_q3 - m)
            if pen > 0.0:
                return max(-min(self.v_rc, self.k_rc * pen), self.qd_prev[2] - ramp)
        else:
            pen = (self.elbow_q3 + m) - q[2]
            if pen > 0.0:
                return min(min(self.v_rc, self.k_rc * pen), self.qd_prev[2] + ramp)
        return None

    def _recentre(self, q, lb, ub):
        """The bound toward q3* becomes the (negative) re-centre rate. A one-sided bound, not a
        cost: leaving the band faster (e.g. an inward command) stays free. (A soft quadratic
        pull was tried: it brakes fast inward motion; stretch_wrist_combo 0.87 -> 0.52-0.76.)"""
        t = self._recentre_target(q)
        if t is None:
            return
        if self.elbow_side < 0:
            ub[2] = min(ub[2], t)
            lb[2] = min(lb[2], ub[2])
        else:
            lb[2] = max(lb[2], t)
            ub[2] = max(ub[2], lb[2])

    def _shoulder_geom(self, z, pj):
        """(rho_s, rho, e_r, e_l, Jwc): signed wrist-centre offset from the J1 axis along the
        arm-plane radial direction e_r = a2 x a1 (continuous through the axis), its magnitude,
        the lateral unit vector e_l = a1 x e_r, and the 3x3 wrist-centre position Jacobian."""
        a1, wc = z[0], pj[4]
        dv = wc - pj[0]
        rv = dv - float(dv @ a1) * a1
        er = np.cross(z[1], a1)
        er /= max(np.linalg.norm(er), 1e-9)
        el = np.cross(a1, er)
        Jwc = np.cross(z[:3], wc - pj[:3]).T
        return float(rv @ er), float(np.linalg.norm(rv)), er, el, Jwc

    def _probe_side(self, q, d_pair, ch, S, band=True, own=None):
        """Two-sided probe (null_escape style, extended): for each candidate joint direction
        returns a score or None if rejected. Rejection: second-order retreat against the command
        beyond pr_ret, or ANY near-singular weighted sigma decreasing faster than pr_sig_tol.
        own = index of the mode being escaped: its |sigma| is V-shaped about the singularity, so
        a start a few mrad off it would see a falsely negative local slope on the crossing side;
        it is judged at the probe end point instead (must not end lower than it starts).
        Ranking: progress along the command, then joint headroom."""
        R0, p0, _, _ = self.fk.frames(q)
        near = np.where(S < self.pr_sig_e)[0]
        if own is not None:
            near = near[near != own]
        out = []
        for d in d_pair:
            if d is None:
                out.append(None)
                continue
            head = 4.0
            for i in range(6):
                if d[i] > 0.05:
                    head = min(head, (self.hi[i] - q[i]) / d[i])
                elif d[i] < -0.05:
                    head = min(head, (self.lo[i] - q[i]) / d[i])
            if not band:
                pass
            elif d[2] > 0.05 and self.elbow_side < 0:
                head = min(head, (self.elbow_q3 - self.elbow_margin - q[2]) / d[2])
            elif d[2] < -0.05 and self.elbow_side > 0:
                head = min(head, (self.elbow_q3 + self.elbow_margin - q[2]) / d[2])
            if head < 0.02:
                out.append(None)
                continue
            qp = q + self.pr_step * d
            Rp, pp, zp, pjp = self.fk.frames(qp)
            dx = self.Wm * np.concatenate([pp - p0, _rot_log(Rp @ R0.T)])
            prog = float(dx @ ch) / self.pr_step
            if prog < -self.pr_ret:
                out.append(None)
                continue
            if own is not None:
                Sp = np.linalg.svd(self.fk.jac(pp, zp, pjp) * self.Wm[:, None], compute_uv=False)
                if Sp[own] < S[own]:
                    out.append(None)
                    continue
            if len(near):
                Re, pe2, ze, pje = self.fk.frames(q + self.pr_eps * d)
                Se = np.linalg.svd(self.fk.jac(pe2, ze, pje) * self.Wm[:, None], compute_uv=False)
                if np.min((Se[near] - S[near]) / self.pr_eps) < -self.pr_sig_tol:
                    out.append(None)
                    continue
            out.append((prog, min(head, 2.5)))
        return out

    def _elbow_latch(self, q, v, Vt, S, pj):
        """Exact-stretch start (q0 within elbow_tie of q3*): choose the elbow branch on the first
        commanded tick. The near branch (q3 < q3*) is canonical: the far one has only ~0.5 rad
        before the J3 limit and an inward command there drives J3 into it.
          - a command with an outward (reach-increasing) component never changes the side the
            start is on: a push must not cross q3*;
          - otherwise the two-sided probe along +/- the stretch mode (the near-singular
            right-singular vector with the largest J3 share) may only VETO the near branch:
            the far branch is taken iff the near probe is rejected (second-order retreat against
            the command, or ANY near-singular sigma falling) and the far one is not.
        (Ranking by headroom along the singular vector was tried and dropped: the vector's J2
        share made a nearby J2 limit pick the far branch for an outward push.)"""
        self._elbow_pending = False
        if float(v[:3] @ (pj[4] - pj[1])) > 0.0:
            return
        near = np.where(S < self.pr_sig_e)[0]
        if not len(near):
            side = -1.0
        else:
            k = int(near[np.argmax(np.abs(Vt[near, 2]))])
            dk = Vt[k] * math.copysign(1.0, Vt[k, 2])
            side = -1.0
            if abs(dk[2]) >= 0.2:
                c = self.Wm * v
                ch = c / max(np.linalg.norm(c), 1e-9)
                up, dn = self._probe_side(q, (dk, -dk), ch, S, band=False, own=k)
                if dn is None:
                    side = 1.0 if up is not None else self.elbow_side
        self.elbow_side = side

    def _sh_probe_side(self, q, J, v, vl, Jwc, er, S):
        """Two-sided probe for the shoulder escape side (+1: wrist centre toward +e_r): returns
        +/-1, or 0 when both sides are rejected (probe or no J1 room)."""
        # candidate joint directions moving the wrist centre along +/- e_r (J2/J3 only;
        # J1's own first-order tool motion would swamp the comparison)
        c23 = np.linalg.lstsq(Jwc[:, 1:3], er, rcond=None)[0]
        ds = []
        for sgn in (1.0, -1.0):
            dd = np.zeros(6)
            dd[1:3] = sgn * c23
            dd /= max(np.linalg.norm(dd), 1e-9)
            ds.append(dd)
        c = self.Wm * v
        ch = c / max(np.linalg.norm(c), 1e-9)
        A_, B_ = self._probe_side(q, ds, ch, S)
        if A_ is None and B_ is None:
            return 0.0
        # the lever is useless if J1 cannot turn the way that side needs (vl * side); with
        # sh_j1hold the wrist must also be able to hold the tool orientation against that J1
        # turn (its counter-rotation can run J4/J5/J6 into a limit first)
        dw1 = np.linalg.lstsq(J[3:, 3:], -J[3:, 0], rcond=1e-3)[0] if self.sh_j1hold else None
        rooms = []
        for sgn, res in ((1.0, A_), (-1.0, B_)):
            if res is None:
                rooms.append(None)
                continue
            j1 = math.copysign(1.0, vl * sgn)
            r1 = (self.hi[0] - q[0]) if j1 > 0 else (q[0] - self.lo[0])
            if self.sh_j1hold:
                for i in range(3, 6):
                    di = j1 * dw1[i - 3]
                    if di > 0.05:
                        r1 = min(r1, (self.hi[i] - q[i]) / di)
                    elif di < -0.05:
                        r1 = min(r1, (self.lo[i] - q[i]) / di)
            rooms.append(None if r1 < self.sh_j1room else (res[0], min(res[1], r1)))
        A_, B_ = rooms
        if A_ is None and B_ is None:
            return 0.0
        if A_ is None or B_ is None:
            side = 1.0 if B_ is None else -1.0
        elif abs(A_[0] - B_[0]) > self.pr_ret:          # second-order progress
            side = 1.0 if A_[0] > B_[0] else -1.0
        elif max(A_[1], B_[1]) > 1.3 * min(A_[1], B_[1]):  # headroom
            side = 1.0 if A_[1] > B_[1] else -1.0
        else:                                          # canonical
            side = 1.0
        return side

    def _shoulder_bias(self, q, z, pj, pe, J, v, S, H, g):
        """Shoulder escape. With the wrist centre (near) on the J1 axis, a lateral wrist-centre
        demand v_lat needs J1 at |v_lat|/rho: lost at rho = 0. The only recovery is to move the
        wrist centre radially (J2/J3) so J1 gets a lever. Adds the soft cost
            mu_sh * gate * (e_r . Jwc qd - r)^2,  r = side * min(sh_vr |v_lat|, sh_kr (rho_t - rho))
        with target radius rho_t = |v_lat| / sh_w1. Side: the current side once rho > sh_lock,
        else the two-sided probe (progress, near-singular sigma slopes, headroom incl. J1)."""
        rho_s, rho, er, el, Jwc = self._shoulder_geom(z, pj)
        wc = pj[4]
        # lateral wrist-centre demand of the stick (the w x r part, a rotation command's lever on
        # the 0.19 m tool offset, is only counted at sh_rot: giving it up translates the tool by
        # at most |w| 0.19 m/s, while an escape would move the wrist centre by ~|v_lat|/sh_w1)
        v_wc = v[:3] - self.sh_rot * np.cross(v[3:], pe - wc)
        vl = float(v_wc @ el)
        need = abs(vl) / (max(rho, 1e-6) * self.sh_w1)
        gate = _smooth((need - self.sh_need0) / self.sh_need_w) * _smooth(abs(vl) / self.sh_demand)
        if self.bu_strict and self.bu_sh_off and self.boot_unfold:   # [FINAL] hook: no escape while unfolding
            gate *= 1.0 - min(1.0, 2.0 * self.bu_lvl)
        if abs(rho_s) > self.sh_lock:
            self.sh_side = 0.0                  # clearly on one side: no latch needed
        if gate <= 0.0:
            return 0.0
        if abs(rho_s) > self.sh_lock:
            side = math.copysign(1.0, rho_s)
        else:
            side = self.sh_side
            if side == 0.0:
                side = self._sh_probe_side(q, J, v, vl, Jwc, er, S)
                if side == 0.0:
                    return 0.0
                self.sh_side = side
        # J1 must be free to turn the way the lever needs, else the escape only adds off-motion
        j1 = math.copysign(1.0, vl * side)
        room1 = (self.hi[0] - q[0]) if j1 > 0 else (q[0] - self.lo[0])
        gate *= _smooth(room1 / self.sh_j1room)
        if gate <= 0.0:
            return 0.0
        # a commanded radial motion toward (and through) the axis is followed, not fought
        vr = float(v_wc @ er)
        gate *= _smooth(1.0 + side * vr / (self.sh_rfrac * abs(vl) + 1e-9))
        if gate <= 0.0:
            return 0.0
        rho_t = abs(vl) / self.sh_w1
        # target radial wrist-centre speed: the commanded radial component plus the escape
        r = vr + side * min(self.sh_vr * abs(vl), self.sh_kr * max(rho_t - side * rho_s, 0.0))
        row = np.zeros(6)
        row[:3] = er @ Jwc                      # radial wrist-centre velocity per joint rate
        w = self.mu_sh * gate
        H[:6, :6] += w * np.outer(row, row)
        g[:6] -= w * row * r
        return gate * r

    # ------------------------------------------------------------------
    def step(self, q, twist):
        q = np.asarray(q, float).reshape(6)
        v = np.asarray(twist, float).reshape(6)
        dt = self.dt
        bad_tw = False
        self._fstop, self._pin, self._resp = 1.0, [], 0.0   # [hygiene] per-tick graft-#2 state (info())
        self._g_stop = 0.0                                  # [MERGE] creep-budget gate of this tick
        self._qdp_in = self.qd_prev.copy()                  # [hygiene] rate memory at tick start (info())
        if self.hygiene:                                   # [hygiene] hook: sanitize inputs
            q, v, bad_tw = self._sanitize(q, v)
        R, pe, z, pj = self.fk.frames(q)
        J = self.fk.jac(pe, z, pj)
        released = not bool(np.any(np.abs(v) > 1e-9))
        if released:
            self.p_ref, self.R_ref = pe.copy(), R.copy()
            fb = np.zeros(6)
            self._g_hold, self._g_low = 0.0, 0              # [FINAL] stop-gate hold ends with the push
        else:
            ep = self.p_ref - pe
            er = _rot_log(self.R_ref @ R.T)
            npn, nrn = np.linalg.norm(ep), np.linalg.norm(er)
            if npn > self.leash_p:
                ep *= self.leash_p / npn
                self.p_ref = pe + ep
            if nrn > self.leash_r:
                er *= self.leash_r / nrn
                self.R_ref = _rot_exp(er) @ R
            fb = self.k_fb * np.concatenate([ep, er])

        Wp = self.Wp
        JW = J * Wp[:, None]
        U, S, Vt = np.linalg.svd(JW)
        lam2 = np.where(S < self.sigma0, self.lam_max ** 2 * (1.0 - (S / self.sigma0) ** 2), 0.0)
        Dm = (Vt.T * lam2) @ Vt + self.mu * np.eye(6)

        r_sw, gate, need = 0.0, 0.0, 0.0
        if self.swing and not released:
            if self.sw_prop or self.sw_branch or self.sw_couple:      # [WRIST TRACK] hook
                r_sw, gate, need = self._wrist_swing(q, z, pj, pe, J, v + fb, v)
            else:
                r_sw, gate, need = self._swing_pref(q, z, pj, pe, J, v + fb)
            if self.sw_gate_rise > 0.0:                # [FINAL] hook: the n0 weight rises over sw_gate_rise
                gate = min(gate, self._sw_gate + dt / self.sw_gate_rise)
        if self.sw_gate_rise > 0.0:
            self._sw_gate = gate
        if released and self.sw_acc_cap:            # [FINAL] hook: the lost-rotation integral leaks
            self.sw_acc *= 1.0 - dt / self.sw_acc_tau  #   while released (it survives a continuation reset)

        # ---- QP in x = [qd(6), s_l, s_a]
        A = np.zeros((6, 8))
        A[:, :6] = JW
        wl = Wp[:3] * v[:3]
        wa = Wp[3:] * v[3:]
        A[:3, 6] = -wl
        A[3:, 7] = -wa
        b = Wp * fb
        H = A.T @ A
        g = -A.T @ b
        H[:6, :6] += Dm
        if gate > 0.0:
            ws = self.mu_sw * gate
            H[:6, :6] += ws * np.outer(self.n0, self.n0)
            g[:6] -= ws * self.n0 * (math.sqrt(2.0) * r_sw)
        self._cmd_active = not released             # [ELBOW TRACK] read by _recentre
        if self._elbow_pending and not released:     # [ELBOW TRACK] hook: exact-stretch branch probe
            self._elbow_latch(q, v, Vt, S, pj)
        sh = 0.0
        if self.sh_escape and not released:          # [ELBOW TRACK] hook: shoulder escape bias
            sh = self._shoulder_bias(q, z, pj, pe, J, v, S, H, g)
        if self.elbow_cross:                         # [MERGE] hook: band wall only for outward demand
            self._elbow_cross_gate(q, z, pj, pe, v + fb, released, v)   # [FINAL] + stick
        lb, ub = self._bounds(q)
        lo = np.concatenate([lb, [0.0, 0.0]])
        hi = np.concatenate([ub, [1.0, 1.0]])
        C, d = self.C, np.concatenate([lo, -hi])
        if self.neo and not released:
            rows, rhs = self._neo_rows(q, S, U, Vt)
            if rows:
                C = np.vstack([C] + rows)
                d = np.concatenate([d, rhs])
        nl, na = float(wl @ wl), float(wa @ wa)
        bu_lvl = 0.0
        if self.boot_unfold:                      # [graft #7 hook 1/3] boot-corner posture cost
            bu = self._unfold_terms(q, J, v, released)
            if bu is not None:
                H[np.arange(6), np.arange(6)] += bu[0]
                g[:6] += bu[1]
                bu_lvl = bu[2]

        def solve(scale):
            Hs, gs = H.copy(), g.copy()
            cl = scale * self.rho_l * nl + 1e-9
            ca = scale * self.rho_a * na + 1e-9
            Hs[6, 6] += cl
            gs[6] -= cl
            Hs[7, 7] += ca
            gs[7] -= ca
            x, act, ok = solve_qp(Hs, gs, C, d)
            if not ok or not np.all(np.isfinite(x)):
                x = np.clip(x if np.all(np.isfinite(x)) else np.zeros(8), lo, hi)
            return np.clip(x, lo, hi), act

        x, act = solve(1.0)
        u = 0.0
        if self.adapt and not released and self.stop_creep and (self.stop_ss or self.stop_fall > 0.0):
            # [FINAL] hook: graft-#2 stop gate latched / rate-limited (optionally decided accel-free; _stop_ss)
            urel = 1.0 + self.bu_relax * bu_lvl
            ufun = lambda xx: self._unwanted_ratio(Wp * (J @ xx[:6] - fb), wl, wa) / urel  # noqa: E731
            u = ufun(x)
            f = 1.0
            if u > self.u0:
                f = self.rho_lo + (1.0 - self.rho_lo) * (1.0 - _smooth((u - self.u0) / (self.u1 - self.u0)))
                if u > self.u1:
                    f *= (self.u1 / u) ** self.u_pow
            f *= self._stop_ss(q, JW, wl, wa, H, g, C, d, nl, na, ufun, x, lb, ub)
            if f < 1.0:
                x, act = solve(f)
        elif self.adapt and not released:
            u = self._unwanted_ratio(Wp * (J @ x[:6] - fb), wl, wa)
            u /= 1.0 + self.bu_relax * bu_lvl     # [graft #7 hook 2/3] permissive (SNS-like) in the boot corner
            if u > self.u0:
                f = self.rho_lo + (1.0 - self.rho_lo) * (1.0 - _smooth((u - self.u0) / (self.u1 - self.u0)))
                if u > self.u1:          # keep shrinking: mostly-sideways motion should all but stop
                    f *= (self.u1 / u) ** self.u_pow
                if self.stop_creep:      # [hygiene] hook, graft #2: infeasible -> stop, don't creep
                    # [MERGE] the free-probe u gets the same boot-corner relaxation as u (consistent resp)
                    urel = 1.0 + self.bu_relax * bu_lvl
                    f *= self._stop_factor(u, x, lb, ub, q, JW, wl, wa,
                                           (H, g, C, d, nl, na,
                                            lambda xx: self._unwanted_ratio(Wp * (J @ xx[:6] - fb), wl, wa) / urel))
                x, act = solve(f)
        qd = x[:6]
        s_l, s_a = float(x[6]), float(x[7])
        # [graft #7 hook 3/3] stall signal for the next tick: min slack scale (s_a weighted by bu_ang)
        s_now = min(s_l if nl > 1e-12 else 1.0, 1.0 - self.bu_ang * (1.0 - s_a) if na > 1e-12 else 1.0)
        if self.bu_tau_s > 0.0 and not released:   # [FINAL] low-pass: no one-tick stall/unstall feedback loop
            s_now = self.bu_sprev + min(1.0, dt / self.bu_tau_s) * (s_now - self.bu_sprev)
        self.bu_sprev = s_now
        if self.hygiene:   # [hygiene] hook: an out-of-range q is ramped in by _oor_guard, never snapped
            qn = np.clip(q + qd * dt, np.minimum(self.kin.lower, q), np.maximum(self.kin.upper, q))
        else:
            qn = np.clip(q + qd * dt, self.kin.lower, self.kin.upper)
        self.qd_prev = (qn - q) / dt
        if self.creep_budget:            # [MERGE] creep budget bookkeeping (see _creep_update)
            self._creep_update(J, released, wl, wa)
        if self.boot_unfold and self.bu_strict and self.bu_budget > 0.0:   # [FINAL] hook: unfold budget
            if bu_lvl > 0.0 and not released:
                unw = self._unw(J, wl, wa)      # only sideways motion NOT matched by progress is spent
                self.bu_acc += dt * min(1.0, 2.0 * bu_lvl) * max(0.0, unw - self.bu_kprog * self._along)
            else:
                self.bu_acc *= 1.0 - dt / self.bu_btau
        if not released:
            # reference advances by the scaled command plus beta x the deliberate residual the
            # QP chose to accept (J qd - S v); beta = 1 means CLIK only fights integration error.
            sv = np.concatenate([s_l * v[:3], s_a * v[3:]])
            adv = sv + self.beta_ref * (J @ qd - sv - fb)
            self.p_ref = self.p_ref + adv[:3] * dt
            self.R_ref = _rot_exp(adv[3:] * dt) @ self.R_ref
        # [hygiene] hook: fixed-size diagnostics, overwritten every tick (read via info())
        self.diag = dict(u=u, s_l=s_l, s_a=s_a, smin=float(S[-1]), gate=gate, need=need, r_sw=r_sw, act=act,
                         q=q, qd=qd, lb=lb, ub=ub, released=released, bad_twist=bad_tw,
                         sh=sh, boot=bu_lvl)       # [MERGE] elbow 'sh' and boot 'boot' diagnostics
        if self.hygiene:
            self._guard_state(qn, pe, R)
        else:
            self.q_last = qn.copy()                # [FINAL] continuation-reset reference
        self._stepped = True
        return qn

    # ------------------------------------------------------------------
    # [hygiene track] graft #2 + #8 helpers (new methods only)
    # ------------------------------------------------------------------
    def _pinned(self, x, lb, ub, q):
        """Joints whose position bound is active in the first solve while sitting at the limit."""
        pin = []
        for i in self.pin_joints:
            if x[i] >= ub[i] - 1e-6 and self.hi[i] - q[i] < self.pin_tol:
                pin.append((i, 1))
            elif x[i] <= lb[i] + 1e-6 and q[i] - self.lo[i] < self.pin_tol:
                pin.append((i, -1))
        return pin

    def _reach_loss(self, JWc, t):
        """|part of t outside the (numerically) reachable span of the columns JWc| / |t|."""
        Uc, Sc, _ = np.linalg.svd(JWc, full_matrices=False)
        Uk = Uc[:, Sc > self.pin_sig]
        return float(np.linalg.norm(t - Uk @ (Uk.T @ t))) / max(float(np.linalg.norm(t)), 1e-12)

    def _free_probe(self, pin, lb, ub, qp):
        """u of the first (scale 1) solve with the pinned joints' position bounds opened to
        the velocity box: the unwanted motion that would remain WITHOUT the pin."""
        H, g, C, d, nl, na, ufun = qp
        Hs, gs = H.copy(), g.copy()
        cl, ca = self.rho_l * nl + 1e-9, self.rho_a * na + 1e-9
        Hs[6, 6] += cl
        gs[6] -= cl
        Hs[7, 7] += ca
        gs[7] -= ca
        d = d.copy()
        for i, sg in pin:
            if sg > 0:
                d[8 + i] = -max(ub[i], self.vmax[i])
            else:
                d[i] = min(lb[i], -self.vmax[i])
        x, _, ok = solve_qp(Hs, gs, C, d)
        if not ok or not np.all(np.isfinite(x)):
            return None
        return ufun(x)

    def _stop_factor(self, u, x, lb, ub, q, JW, wl, wa, qp=None):
        """rho multiplier for graft #2: 1 = keep the base behaviour, -> rho_stop = stop (C1 ramps).

        Pinned (a joint sits on its position limit with that bound active) AND responsible
        (pin_probe: the unwanted/along ratio the pin causes, u - u_free, exceeds pin_r0..pin_r1,
        where u_free re-solves with the pinned bounds opened; else: freeing it would put the
        command back in reach, reach-loss difference > pin_r0..pin_r1) AND unwanted/along >
        u_pin0..u_pin1: the residual is structural, so the slow-down reward vanishes and the
        QP stands still instead of creeping sideways. Responsibility keeps lost-rank cases
        whose sideways motion is NOT caused by the pin (boot corner, singular wrist) on the base
        behaviour. stop_generic adds a u_stop0..u_stop1 ramp with nothing pinned."""
        self._pin = self._pinned(x, lb, ub, q)
        f = 1.0
        if self._pin:
            g_u = _smooth((u - self.u_pin0) / max(self.u_pin1 - self.u_pin0, 1e-9))
            if g_u > 0.0:
                if self.pin_probe and qp is not None:
                    uf = self._free_probe(self._pin, lb, ub, qp)
                    resp = 0.0 if uf is None else u - uf
                else:
                    t = np.concatenate([wl, wa])
                    free = [i for i in range(6) if all(i != j for j, _ in self._pin)]
                    resp = self._reach_loss(JW[:, free], t) - self._reach_loss(JW, t)
                self._resp = resp
                g = _smooth((resp - self.pin_r0) / max(self.pin_r1 - self.pin_r0, 1e-9)) * g_u
                self._g_stop = g
                if self.creep_budget:    # [MERGE] bounded creep: stop only once the budget is spent
                    g *= _smooth((self.cb_acc - self.cb_free) / max(self.cb_w, 1e-9))
                f = 1.0 - (1.0 - self.rho_stop) * g
        if self.stop_generic:
            f = min(f, 1.0 - (1.0 - self.rho_stop) * _smooth((u - self.u_stop0) / max(self.u_stop1 - self.u_stop0, 1e-9)))
        self._fstop = f
        return f

    def _stop_ss(self, q, JW, wl, wa, H, g, C, d, nl, na, ufun, x1, lb1, ub1):
        """[FINAL] graft-#2 stop gate with a latch. The merged stop factor closed a one-tick loop through
        qd_prev (a stopped tick looks 'not responsible' next tick, and so on): a period-2 limit cycle,
        f alternating 0.02/0.19/0.04/0.34, a joint buzzing at 20 rad/s^2 (verifier). Default: the gate is
        decided as before on the first (accel-boxed) solve, then LATCHED: it rises at once, is held for
        stop_latch after its last rise and only then falls at dt/stop_fall per tick. Option stop_ss: decide
        it on the same QP without the acceleration box instead (also loop-free, but stops more often).
        Returns the rho multiplier."""
        self._pin = []
        gr = 0.0
        if not self.stop_ss:             # latch only: decide on the first (accel-boxed) solve as before
            u1 = ufun(x1)
            if u1 > self.u0 or self.stop_generic:
                f0 = self._stop_factor(u1, x1, lb1, ub1, q, JW, wl, wa, (H, g, C, d, nl, na, ufun))
                gr = (1.0 - f0) / (1.0 - self.rho_stop)
        elif any(self.hi[i] - q[i] < self.pin_tol or q[i] - self.lo[i] < self.pin_tol for i in self.pin_joints):
            lbn, ubn = self._lbub_na
            dn = d.copy()
            dn[:6] = lbn
            dn[8:14] = -ubn
            Hs, gs = H.copy(), g.copy()
            cl, ca = self.rho_l * nl + 1e-9, self.rho_a * na + 1e-9
            Hs[6, 6] += cl
            gs[6] -= cl
            Hs[7, 7] += ca
            gs[7] -= ca
            x0, _, ok = solve_qp(Hs, gs, C, dn)
            if ok and np.all(np.isfinite(x0)):
                u0 = ufun(x0)
                if u0 > self.u0 or self.stop_generic:
                    f0 = self._stop_factor(u0, x0, lbn, ubn, q, JW, wl, wa, (H, g, C, dn, nl, na, ufun))
                    gr = (1.0 - f0) / (1.0 - self.rho_stop)
        gh = gr
        if self.stop_fall > 0.0:
            if gr >= self._g_hold:
                self._g_low = 0
            else:                        # latched: hold for stop_latch, then fall at dt/stop_fall per tick
                self._g_low += 1
                gh = self._g_hold if self._g_low <= self.stop_latch_n else max(gr, self._g_hold - self.dt / self.stop_fall)
        self._g_hold = gh
        f = 1.0 - (1.0 - self.rho_stop) * gh
        self._fstop = f
        return f

    def _unw(self, J, wl, wa):
        """[FINAL] weighted sideways speed (m-eq/s) of the rate just commanded (qd_prev) w.r.t. the stick."""
        a = self.Wp * (J @ self.qd_prev)
        unw2, along = 0.0, 0.0
        for sl, w in ((slice(0, 3), wl), (slice(3, 6), wa)):
            ag = a[sl]
            nw = math.sqrt(float(w @ w))
            if nw > 1e-9:
                c = float(ag @ w) / nw
                along += max(c, 0.0)
                unw2 += float(ag @ ag) - c * c + min(c, 0.0) ** 2
            else:
                unw2 += float(ag @ ag)
        self._along = along
        return math.sqrt(max(unw2, 0.0))

    def _creep_update(self, J, released, wl, wa):
        """[MERGE] creep budget: integrate the sideways (unwanted) weighted tool motion of the
        command actually sent while the pinned-stop condition holds; leak it back otherwise; a
        release resets it (every new push gets a fresh, bounded creep allowance)."""
        if released:
            if self.cb_persist:          # [FINAL] a release does not refill the budget: it only leaks
                self.cb_acc *= 1.0 - self.dt / self.cb_tau
            else:
                self.cb_acc = 0.0
            return
        if self._g_stop > 0.0:
            if self.cb_persist:          # [FINAL] a fresh allowance only for a different pinned joint/side
                key = frozenset(self._pin)
                if self.cb_key and not (key & self.cb_key):
                    self.cb_acc = 0.0
                self.cb_key = key
            a = self.Wp * (J @ self.qd_prev)
            unw2 = 0.0
            for sl, w in ((slice(0, 3), wl), (slice(3, 6), wa)):
                ag = a[sl]
                nw = math.sqrt(float(w @ w))
                if nw > 1e-9:
                    c = float(ag @ w) / nw
                    unw2 += float(ag @ ag) - c * c + min(c, 0.0) ** 2
                else:
                    unw2 += float(ag @ ag)
            self.cb_acc += self.dt * self._g_stop * math.sqrt(max(unw2, 0.0))
        else:
            self.cb_acc *= 1.0 - self.dt / self.cb_tau

    def _sanitize(self, q, v):
        """Returns (q, v, bad_twist). A non-finite or absurd twist is a release (zero twist):
        the solver brakes within its acceleration box. A non-finite q cannot be servoed: the
        solver continues from its own last output (open loop, that IS the commanded pose) as a
        release, so it brakes instead of freezing in one tick."""
        bad = self._bad_q = not bool(np.all(np.isfinite(q)))
        if bad:
            q = self.q_last.copy()
        if bad or not np.all(np.isfinite(v)) or float(np.max(np.abs(v))) > self.twist_max:
            v = np.zeros(6)
            bad = True
        return q, v, bad

    def _guard_state(self, qn, pe, R):
        """Never let a bad tick poison the internal state (reference, rate memory, last q)."""
        if not (np.all(np.isfinite(self.p_ref)) and np.all(np.isfinite(self.R_ref))):
            self.p_ref, self.R_ref = pe.copy(), R.copy()
        if not np.all(np.isfinite(self.qd_prev)):
            self.qd_prev = np.zeros(6)
        if np.all(np.isfinite(qn)):
            self.q_last = qn.copy()

    _KIND_RANK = {'out of range': 0, 'position': 1, 'elbow': 2, 'velocity': 4, 'accel': 5, 'guard': 1}

    def _bound_kind(self, i, side, q, qdp):
        """Which of the stacked bounds set this (joint, side) limit. Recomputed lazily for info()."""
        lo_h, hi_h, dt = self.kin.lower, self.kin.upper, self.dt
        if (side > 0 and q[i] < lo_h[i] - 1e-9) or (side < 0 and q[i] > hi_h[i] + 1e-9):
            return 'out of range'
        cand = [('velocity', self.vmax[i]),
                ('position', self._vlim((self.hi[i] - q[i]) if side > 0 else (q[i] - self.lo[i]), self.a_lim)),
                ('guard', ((hi_h[i] - q[i]) if side > 0 else (q[i] - lo_h[i])) / dt),
                ('accel', side * qdp[i] + self.amax * dt)]
        if i == 2 and ((side > 0) == (self.elbow_side < 0)):
            dd = (self.elbow_q3 - self.elbow_margin - q[2]) if side > 0 else (q[2] - self.elbow_q3 - self.elbow_margin)
            cand.append(('elbow', self._vlim(dd, self.a_elb)))
        return min(cand, key=lambda c: c[1])[0]

    def info(self):
        """Cheap status for the node's status topic (computed on demand from the last tick).

        keys: s_lin, s_ang, unwanted_ratio, swing_gate (0..1) / swing_on, sigma_min,
              active_bounds [{joint (1-based), bound '+'/'-', kind}], active_ids ['J6+:position'],
              stopped_infeasible (graft #2 fired), bad_twist, limiting (human-readable)."""
        d = self.diag
        out = dict(s_lin=float(d.get('s_l', 1.0)), s_ang=float(d.get('s_a', 1.0)),
                   unwanted_ratio=float(d.get('u', 0.0)), swing_gate=float(d.get('gate', 0.0)),
                   swing_on=bool(d.get('gate', 0.0) > 0.0), sigma_min=float(d.get('smin', float('nan'))),
                   released=bool(d.get('released', True)), bad_twist=bool(d.get('bad_twist', False)),
                   active_bounds=[], active_ids=[], stopped_infeasible=False, limiting='idle')
        out['bad_q'] = bool(getattr(self, '_bad_q', False))
        if 'qd' not in d:
            return out
        q, qd, lb, ub = d['q'], d['qd'], d['lb'], d['ub']
        qdp = getattr(self, '_qdp_in', np.zeros(6))
        act = []
        for i in range(6):
            for side, hit in ((1, qd[i] >= ub[i] - 1e-6 and ub[i] < self.vmax[i] - 1e-6 or qd[i] >= self.vmax[i] - 1e-6),
                              (-1, qd[i] <= lb[i] + 1e-6 and lb[i] > -self.vmax[i] + 1e-6 or qd[i] <= -self.vmax[i] + 1e-6)):
                if hit:
                    k = self._bound_kind(i, side, q, qdp)
                    act.append(dict(joint=i + 1, bound='+' if side > 0 else '-', kind=k))
        out['active_bounds'] = act
        out['active_ids'] = [f"J{a['joint']}{a['bound']}:{a['kind']}" for a in act]
        out['stopped_infeasible'] = bool(getattr(self, '_fstop', 1.0) < 0.5 and not out['released'])
        out['pinned'] = [f"J{i + 1}{'+' if sg > 0 else '-'}" for i, sg in getattr(self, '_pin', [])]
        out['pin_responsibility'] = float(getattr(self, '_resp', 0.0))
        out['limiting'] = self._limiting(out, q, act)
        return out

    def _limiting(self, out, q, act):
        if out['bad_q']:
            return 'invalid joint state: braking from last command'
        if out['bad_twist']:
            return 'invalid twist: treated as release'
        for j in range(6):
            if q[j] > self.kin.upper[j] + 1e-9 or q[j] < self.kin.lower[j] - 1e-9:
                return f"J{j + 1} outside {'+' if q[j] > self.kin.upper[j] else '-'}limit: recovering"
        if out['released']:
            return 'braking' if float(np.max(np.abs(self.diag['qd']))) > 1e-3 else 'idle'
        slowed = min(out['s_lin'], out['s_ang']) < 0.98
        if not (slowed or out['stopped_infeasible'] or out['swing_on']):
            return 'ok'
        pre = 'blocked: ' if out['stopped_infeasible'] else ('slowed: ' if slowed else '')
        pos = [a for a in act if a['kind'] in ('position', 'guard', 'elbow')]
        if pos:
            a = min(pos, key=lambda a: self._KIND_RANK[a['kind']])
            if a['kind'] == 'elbow':
                return pre + 'elbow stretched'
            j = a['joint'] - 1
            near = (self.kin.upper[j] - q[j]) if a['bound'] == '+' else (q[j] - self.kin.lower[j])
            return pre + f"J{a['joint']} {'at' if near < 0.02 else 'near'} {a['bound']}limit"
        if out['swing_on']:
            return pre + 'wrist straight: reconfiguring'
        if abs(math.sin(q[4])) < 0.1:
            return pre + 'wrist straight'
        if abs(q[2] - self.elbow_q3) < 0.15:
            return pre + 'elbow stretched'
        _, _, z, pj = self.fk.frames(q)
        wc = pj[4] - pj[0]
        if np.linalg.norm(wc - (wc @ z[0]) * z[0]) < 0.05:
            return pre + 'shoulder singularity'
        sp = [a for a in act if a['kind'] in ('velocity', 'accel')]
        if sp:
            return pre + f"J{sp[0]['joint']} {'speed' if sp[0]['kind'] == 'velocity' else 'accel'} limit"
        return pre + 'near singular'


def make_solver(kin, dt, **params):
    return QPServo(kin, dt, **params)
