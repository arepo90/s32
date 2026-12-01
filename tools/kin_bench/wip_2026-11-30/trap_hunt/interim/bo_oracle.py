import sys, numpy as np, json
S='/tmp/claude-1000/-home-arepo--claude-spares-spare-FgABJP/e67861f7-55a2-448d-9e4c-5f4692bfac35/scratchpad'
sys.path.insert(0,S+'/bench'); sys.path.insert(0,S+'/trap')
from kin import ArmKin; from trapfind import command_world, oracle, wrist_centre_radius
kin=ArmKin()
Rr={r['id']:r for r in json.load(open(S+'/trap/res_interim.json'))['results']}
B={r['id']:r for r in json.load(open('backout_interim.json'))}
ids=[int(x) for x in sys.argv[1].split(',')]
for i in ids:
    r=Rr[i]; q=np.array(r['q_final']); n=('-' if r['cmd'][0]=='+' else '+')+r['cmd'][1:]
    v,w=command_world(kin,q,n); o=oracle(kin,q,v,w,seed=i)
    print(i,r['cat'],'fwd',r['cmd'],'prog %.3f off %.3f'%(r['progress'],r['off']),'| back',n,'prog %.3f'%B[i]['back'],'| oracle',o['label'],o['label_strict'],'p1',o['progress1'],'off1',o['off1'],'smin',o['smin_w'],'pf',o['reach_lim']['path_frac'],'dq',o['reach_lim']['dq_inf'],'near',o['near_limit'],'wcR %.4f'%wrist_centre_radius(kin,q),'q5 %.3f q3 %.3f'%(q[4],q[2]))
    np.set_printoptions(precision=3,suppress=True)
    if o['reach_lim']['q_star'] is not None:
        qs=np.array(o['reach_lim']['q_star']); print('   q0   ',q,'\n   q*   ',qs,'\n   dq   ',qs-q, ' wcR* %.4f'%wrist_centre_radius(kin,qs))
    if o['reach_rel']['q_star'] is not None:
        qs=np.array(o['reach_rel']['q_star']); print('   qrel*',qs,'past',o['reach_rel']['past_limits'],'wcR %.4f'%wrist_centre_radius(kin,qs))
