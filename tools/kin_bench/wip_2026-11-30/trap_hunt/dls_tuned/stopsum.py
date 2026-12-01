import json,sys,numpy as np,collections
S='/tmp/claude-1000/-home-arepo--claude-spares-spare-FgABJP/e67861f7-55a2-448d-9e4c-5f4692bfac35/scratchpad'
R={r['id']:r for r in json.load(open(sys.argv[1]))['results']}
Q=json.load(open(sys.argv[2]))
db=json.load(open(S+'/trap/cases.json')); cases={c['id']:c for c in db['cases']}
for nm,sel in [('spec BLOCKED_*',lambda r:r['label'].startswith('BLOCKED')),('strict BLOCKED_*',lambda r:r['label_strict'].startswith('BLOCKED'))]:
    sub=[q for q in Q if sel(R[q['id']])]
    a=lambda k:np.array([q[k] for q in sub])
    st=[q for q in sub if q['p_late']<0.15]
    print(f"== {nm} n={len(sub)}  late-stuck(p_late<0.15)={len(st)}")
    for grp,g in [('all',sub),('late-stuck',st)]:
        A=lambda k:np.array([q[k] for q in g])
        print(f"  {grp:10s} p_late mean {A('p_late').mean():.3f}  off_late mean {A('off_late').mean():.3f} p90 {np.percentile(A('off_late'),90):.3f} max {A('off_late').max():.3f} | sign-rev>0: {np.sum(A('rev')>0)}  rev>3: {np.sum(A('rev')>3)} | qdd_late p90 {np.percentile(A('qdd_late'),90):.1f} max {A('qdd_late').max():.1f} | end |xd_w| p50 {np.median(A('xd_end')):.4f} p90 {np.percentile(A('xd_end'),90):.4f} max {A('xd_end').max():.4f}")
    print('  joints at limit at end (late-stuck):',collections.Counter(j for q in st for j in q['at_lim_end']).most_common())
    print('  past_limits (oracle relaxed solution) for spec BLOCKED_LIMIT:',collections.Counter(j for q in sub for j in cases[q['id']]['reach_rel']['past_limits'] if R[q['id']]['label_strict']=='BLOCKED_LIMIT').most_common())
    print('  cmd (late-stuck):',collections.Counter(R[q['id']]['cmd'] for q in st).most_common())
    print('  worst off_late among late-stuck:')
    for q in sorted(st,key=lambda q:-q['off_late'])[:6]:
        r=R[q['id']]; print(f"   id={q['id']} {r['cat']} {r['cmd']} {r['label_strict']} p_late={q['p_late']:.3f} off_late={q['off_late']:.3f} rev={q['rev']} xd_end={q['xd_end']:.4f} atlim={q['at_lim_end']}")
    print('  most reversals:')
    for q in sorted(sub,key=lambda q:-q['rev'])[:6]:
        r=R[q['id']]; print(f"   id={q['id']} {r['cat']} {r['cmd']} {r['label_strict']} p_late={q['p_late']:.3f} off_late={q['off_late']:.3f} rev={q['rev']} qdd={q['qdd_late']:.1f} xd_end={q['xd_end']:.4f}")
