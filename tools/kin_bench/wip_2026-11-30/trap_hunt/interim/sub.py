import sys, numpy as np, json
S='/tmp/claude-1000/-home-arepo--claude-spares-spare-FgABJP/e67861f7-55a2-448d-9e4c-5f4692bfac35/scratchpad'
sys.path.insert(0,S+'/bench'); sys.path.insert(0,S+'/trap')
from kin import ArmKin; from trapfind import command_world
kin=ArmKin(); W=np.array([1,1,1,.25,.25,.25]); np.set_printoptions(precision=4,suppress=True,linewidth=200)
db=json.load(open(S+'/trap/cases.json')); C={c['id']:c for c in db['cases']}
for a in sys.argv[1:]:
    i,js=a.split(':'); i=int(i); js=[int(j)-1 for j in js.split(',')]
    c=C[i]; q=np.array(db['configs'][c['cfg']]['q0'])
    cw=W*np.concatenate([kin.R_world_base.T@np.array(c['v_world']),kin.R_world_base.T@np.array(c['w_world'])]); ch=cw/np.linalg.norm(cw)
    free=[j for j in range(6) if j not in js]
    J=(W[:,None]*kin.jacobian(q))[:,free]; U,Sv,Vt=np.linalg.svd(J)
    print(i,c['cmd'],'free',np.array(free)+1,'S',Sv,'demand',U.T@ch)
    # best direction with free joints: pinv
    dq=np.linalg.pinv(J)@ch; y=J@dq; al=y@ch; print('   pinv: along %.3f off %.3f |dq|inf %.2f per unit weighted cmd'%(al,np.linalg.norm(y-al*ch),np.abs(dq).max()))
    for lam in [0.05,0.02,0.01]:
        dq=J.T@np.linalg.solve(J@J.T+lam**2*np.eye(6),ch); y=J@dq; al=y@ch; print('   dls lam %.2f: along %.3f off %.3f |dq|inf %.2f'%(lam,al,np.linalg.norm(y-al*ch),np.abs(dq).max()))
