import json
M={r['case']:r for r in map(json.loads,filter(lambda l:l.startswith('{'),open('bnd_merged.jsonl')))}
B={r['case']:r for r in map(json.loads,filter(lambda l:l.startswith('{'),open('bnd_base.jsonl')))}
for c in M:
    for t,x in (('m',M[c]),('b',B[c])):
        print(f"{c if t=='m' else '':22s} {t} prog {x['progress']} off {x['off']} rev {x['reversals']} qdd {x['qdd_peak']} jerky {x['jerky']} q3 {x['q3_min']}-{x['q3_max']} x{int(x['q3_cross'])} {x.get('j4_travel','')}")
