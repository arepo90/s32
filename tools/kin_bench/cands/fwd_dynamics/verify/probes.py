import sys, os, json, numpy as np
ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '../../..'))
sys.path.insert(0, os.path.join(ROOT, 'bench'))
from kin import ArmKin
import run
from scenarios import V, W, READY, ZERO, SHOULDER, _segs
kin = ArmKin(); X,Y,Z=np.eye(3); O=np.zeros(3); Rw = kin.R_world_base
which = sys.argv[1] if len(sys.argv)>1 else 'solver'
path = os.path.join(ROOT, f'cands/fwd_dynamics/{which}.py') if not which.startswith('bench/') else os.path.join(ROOT, which)
m = run.load_solver(path)
def wax(v): v = Rw@v; return v/np.linalg.norm(v)
def z_at(q): return kin.frames(np.asarray(q,float))[1]
def lost(q): z=z_at(q); return wax(np.cross(z[3],z[4]))
def fmt(r):
    keys=['progress','off','stuck','drift','qd_pk','vel_viol','qdd_pk','jerky','lim_viol','nan']
    s=' '.join(f'{k[:5]}={r[k]:.3f}' if isinstance(r[k],float) else f'{k[:5]}={r[k]}' for k in keys)
    seg=' | '.join(f'{x["i"]}:{x["progress"]:.2f}/{x["off"]:.2f}' if x['progress'] is not None else f'{x["i"]}:-' for x in r['segments'])
    return s+'\n      segs '+seg
P = {}
# 1 tiny commands (1% stick) at boot and at READY
P['tiny_boot_1pct_z'] = dict(q0=ZERO, segs=_segs((2.0, 0.01*V*Z, O), (2.0,O,O)))
P['tiny_boot_1pct_x'] = dict(q0=ZERO, segs=_segs((2.0, 0.01*V*X, O), (2.0,O,O)))
P['tiny_ready_1pct_y'] = dict(q0=READY, segs=_segs((2.0, 0.01*V*Y, O), (2.0,O,O)))
P['tiny_boot_rot_1pct'] = dict(q0=ZERO, segs=_segs((2.0, O, 0.01*W*Z), (2.0,O,O)))
# 2 long push into J6 limit, then release, watch drift
a6 = wax(z_at(READY)[5])
P['hold_J6_limit_10s_release'] = dict(q0=READY, segs=_segs((10.0, O, W*a6), (3.0, O, O)))
# long push into shoulder limit J1 via big yaw then release
P['hold_yaw_10s_release'] = dict(q0=READY, segs=_segs((10.0, O, W*Z), (3.0,O,O)))
# long boundary push then release (drift?)
P['hold_stretch_8s_release'] = dict(q0=READY, segs=_segs((8.0, V*X, O), (3.0,O,O)))
# 3 wiggle across the wrist singularity (feasible J5 direction) at 0.15 s flips
qw = [0.0,-1.7,0.969,0.0,0.05,0.0]; a5 = wax(z_at(qw)[4])
P['wiggle_a5_fast'] = dict(q0=qw, segs=_segs(*[(0.15, O, (1 if i%2==0 else -1)*W*a5) for i in range(20)], (0.5,O,O)))
P['wiggle_lost_fast'] = dict(q0=[0.0,-1.7,0.969,0.0,0.0,0.0], segs=_segs(*[(0.15, O, (1 if i%2==0 else -1)*W*lost([0,-1.7,0.969,0,0,0])) for i in range(20)], (0.5,O,O)))
# translation wiggle near stretched boundary
P['wiggle_boundary_x'] = dict(q0=[0.0,-2.3,2.9727,0,-0.5,0], segs=_segs(*[(0.3, (1 if i%2==0 else -1)*V*X, O) for i in range(12)], (0.5,O,O)))
# 4 lost direction at boot (both signs) and release mid-swing
P['boot_lost_dir'] = dict(q0=ZERO, segs=_segs((3.0, O, W*lost(ZERO)), (0.5,O,O)))
P['boot_lost_dir_neg'] = dict(q0=ZERO, segs=_segs((3.0, O, -W*lost(ZERO)), (0.5,O,O)))
P['lost_release_midswing'] = dict(q0=[0.0,-1.7,0.969,0.0,0.0,0.0], segs=_segs((0.4, O, W*lost([0,-1.7,0.969,0,0,0])), (3.0,O,O)))
# 5 combined: shoulder + wrist singular
qs = list(SHOULDER); qs[4]=0.0
P['shoulder_wrist_combo'] = dict(q0=qs, segs=_segs((1.5, V*Y, O), (1.5, O, W*lost(qs)), (1.5,-V*Y,O),(0.5,O,O)))
# exactly-singular lost dir with J4 near limit (only one branch, near-limit)
qj = [0.0,-1.7,0.969,1.45,0.0,-1.45]
P['lost_j4_j6_near_limits'] = dict(q0=qj, segs=_segs((3.0, O, W*lost(qj)), (0.5,O,O)))
# diagonal mixed translation+lost rotation
P['mixed_trans_lost'] = dict(q0=[0.0,-1.7,0.969,0.0,0.0,0.0], segs=_segs((3.0, 0.7*V*Y, 0.7*W*lost([0,-1.7,0.969,0,0,0])), (0.5,O,O)))
# boundary reversal around the stretch along +x direction at different stick speed
P['stretch_reverse_halfstick'] = dict(q0=READY, segs=_segs((8.0, 0.5*V*X, O), (3.0, -0.5*V*X, O), (0.5,O,O)))
P['stretch_slide_then_in'] = dict(q0=READY, segs=_segs((6.0, V*X, O), (2.0, V*Z, O), (2.0, -V*X, O), (0.5,O,O)))
out={}
for n,sc in P.items():
    r = run.run_scenario(m, kin, sc, {})
    out[n]=r
    print(f'{n:28s} '+fmt(r))
json.dump({k:{kk:vv for kk,vv in v.items()} for k,v in out.items()}, open(os.path.join(os.path.dirname(__file__), f'probes_{os.path.basename(which).replace(".py","")}.json'),'w'), indent=1, default=float)
