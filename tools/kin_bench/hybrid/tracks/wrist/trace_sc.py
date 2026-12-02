import sys, json, os, numpy as np
sys.path.insert(0,'..'); sys.path.insert(0,'../../bench')
import gates, scenarios
kin=gates.ArmKin(); mod=gates.load(sys.argv[1]); params=json.loads(sys.argv[2]); name=sys.argv[3]
every=int(sys.argv[4]) if len(sys.argv)>4 else 10
alt=gates._alt('../../holdout/holdout_scenarios.py'); scs=dict(scenarios.build(kin)); scs.update(alt.build(kin))
sc=scs[name]
Q,C=gates.episode(mod,kin,sc['q0'],sc['segs'],params)
# re-run solver step by step to capture info
s=mod.make_solver(kin,0.01,**params); q=np.array(sc['q0'],float); s.reset(q.copy())
cmd=np.zeros(6); Rw=kin.R_world_base; k=0
for dur,v,w in sc['segs']:
    tgt=np.concatenate([Rw.T@v,Rw.T@w])
    for _ in range(int(round(dur/0.01))):
        cmd=np.concatenate([gates.ramp(cmd[:3],tgt[:3],1.5),gates.ramp(cmd[3:],tgt[3:],5.0)])
        qn=s.step(q.copy(),cmd.copy())
        if k%every==0:
            i=s.info
            m=gates.metrics(kin,np.array([q,qn]),np.array([cmd]))
            print(f"{k*0.01:5.2f} q {np.round(q,3)} prog {m['progress'] if m['progress'] is None else round(m['progress'],2)} r {i.get('r_sw',0):+.3f} g {i.get('gate',0):.2f} need {i.get('need',0):.2f} acc {getattr(s,'sw_acc',0):.3f} sa {i.get('s_a',0):.2f} sl {i.get('s_l',0):.2f}")
        q=qn; k+=1
print(gates.metrics(kin,Q,C))
