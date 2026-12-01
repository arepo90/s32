import json,sys,numpy as np,collections
S='/tmp/claude-1000/-home-arepo--claude-spares-spare-FgABJP/e67861f7-55a2-448d-9e4c-5f4692bfac35/scratchpad'
R={r['id']:r for r in json.load(open(sys.argv[1]))['results']}
F={f['id']:f for f in json.load(open(sys.argv[2]))}
rows=[]
for i,f in F.items():
    r=R[i]; rows.append((r,f))
print('n',len(rows))
gap=[(f['p_qp']-r['progress']) for r,f in rows]
print('mean dls prog %.3f  qp prog %.3f'%(np.mean([r['progress'] for r,f in rows]),np.mean([f['p_qp'] for r,f in rows])))
print('pf1s dist',collections.Counter(round(f['pf1s'],1) for r,f in rows))
print('gap>0.3:',sum(g>0.3 for g in gap),' gap>0.2:',sum(g>0.2 for g in gap),' gap<0 :',sum(g<0 for g in gap))
for r,f in sorted(rows,key=lambda t:-(t[1]['p_qp']-t[0]['progress'])):
    if f['p_qp']-r['progress']>0.15 or r['slow_strict']:
        print(f"id={r['id']:4d} {r['cat']:13s} {r['cmd']:8s} {r['label_strict']:17s} dls={r['progress']:.2f}/{r['p_early']:.2f}/{r['p_late']:.2f} off={r['off']:.2f} | qp={f['p_qp']:.2f}/{f['pe_qp']:.2f} off={f['off_qp']:.2f} | pf1s={f['pf1s']:.2f} rel={f['pf1s_rel']:.2f} near={','.join(r['near_limit']) or '-'}")
