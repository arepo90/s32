import json, sys, collections, numpy as np
S='/tmp/claude-1000/-home-arepo--claude-spares-spare-FgABJP/e67861f7-55a2-448d-9e4c-5f4692bfac35/scratchpad'
sys.path.insert(0,S+'/bench'); sys.path.insert(0,S+'/trap')
from kin import ArmKin
from trapfind import wrist_centre_radius
kin=ArmKin()
R=json.load(open(sys.argv[1] if len(sys.argv)>1 else S+'/trap/res_dls_tuned.json'))['results']
db=json.load(open(S+'/trap/cases.json')); cfgs=db['configs']; cases={c['id']:c for c in db['cases']}
def feat(r):
    q=np.array(cfgs[r['cfg']]['q0'])
    return dict(j5=abs(q[4]), q3=q[2], q3s=abs(q[2]-2.9727), wcr=wrist_centre_radius(kin,q))
def tag(r):
    f=feat(r); t=[]
    if f['j5']<0.15: t.append('wristsing')
    if f['q3s']<0.15: t.append('stretch')
    if f['q3']<0.15: t.append('folded')
    if f['wcr']<0.05: t.append('shoulder')
    return t
cmdtype=lambda c: 'lin' if c[1:] in 'xyz' else ('tool' if 'tool' in c else 'rot')
for name,sel in [('SLOW',lambda r:r['slow']),('SLOW_strict',lambda r:r['slow_strict']),('stuck',lambda r:r['progress']<0.15)]:
    sub=[r for r in R if sel(r)]
    print('=====',name,len(sub))
    print(' label_strict',collections.Counter(r['label_strict'] for r in sub))
    print(' near',collections.Counter(','.join(r['near_limit']) or '-' for r in sub).most_common(12))
    print(' nearjoint',collections.Counter(j for r in sub for j in (r['near_limit'] or ['-'])).most_common())
    print(' sing',collections.Counter(','.join(tag(r)) or '-' for r in sub))
    print(' cmd',collections.Counter(r['cmd'] for r in sub).most_common())
    print(' cmdtype',collections.Counter(cmdtype(r['cmd']) for r in sub))
    print(' cat',collections.Counter(r['cat'] for r in sub))
    if name!='SLOW':
        for r in sorted(sub,key=lambda r:r['progress']):
            f=feat(r)
            print(f"  id={r['id']:4d} {r['cat']:13s} {r['cmd']:8s} {r['label']:13s}/{r['label_strict']:17s} p1={r['progress1']:.2f} pf={r['path_frac']} dq={r['dq_reach']} prog={r['progress']:.3f} pe={r['p_early']:.3f} pl={r['p_late']:.3f} off={r['off']:.2f} near={','.join(r['near_limit']) or '-'} j5={f['j5']:.2f} q3={f['q3']:.2f} wcr={f['wcr']:.3f} q0={np.round(cfgs[r['cfg']]['q0'],3).tolist()}")
