"""Run a solver on a subset of trap cases and compare with the baseline decoupled_wrist result.
usage: subset.py <solver.py> <params-json> [ids.json] [--out f]"""
import json, sys, time, os
import numpy as np
S = '/tmp/claude-1000/-home-arepo--claude-spares-spare-FgABJP/e67861f7-55a2-448d-9e4c-5f4692bfac35/scratchpad'
sys.path.insert(0, S + '/bench'); sys.path.insert(0, S + '/trap')
import trapfind as tf
solver, params = sys.argv[1], json.loads(sys.argv[2])
idsf = sys.argv[3] if len(sys.argv) > 3 else S + '/trap/decoupled_wrist/ids.json'
out = sys.argv[sys.argv.index('--out') + 1] if '--out' in sys.argv else None
db = json.load(open(tf.CASES_PATH)); cfgs = db['configs']
ids = json.load(open(idsf))
cases = [db['cases'][i] for i in ids]
for c in cases: c['q0'] = cfgs[c['cfg']]['q0']
tf._RUN['path'], tf._RUN['params_in'] = solver, params
t0 = time.time()
res = tf.pmap(tf._run_task, cases, 2)
base = {r['id']: r for r in json.load(open(S + '/trap/res_decoupled_wrist.json'))['results']}
rows = []
for c, r in zip(cases, res):
    trap, slow, strict, slow_strict, tpath = tf.classify(c, r)
    rows.append(dict(id=c['id'], cmd=c['cmd'], cat=c['cat'], label=c['label'], label_strict=c['label_strict'],
                     trap=trap, slow=slow, trap_strict=strict, trap_path=tpath, slow_strict=slow_strict,
                     progress=r['progress'], off=r['off'], lim_viol=r['lim_viol'], nan=r['nan']))
def agg(rs, src):
    return dict(trap=sum(r['trap'] for r in rs), tpath=sum(r['trap_path'] for r in rs), tstrict=sum(r['trap_strict'] for r in rs),
                slow=sum(r['slow'] for r in rs), sstrict=sum(r['slow_strict'] for r in rs),
                stuck=sum(r['progress'] < 0.15 for r in rs), prog=round(float(np.mean([r['progress'] for r in rs])), 4),
                off=round(float(np.mean([r['off'] for r in rs])), 4), neg=sum(r['progress'] < -0.02 for r in rs),
                limv=sum(r['lim_viol'] > 0 for r in rs), nan=sum(bool(r['nan']) for r in rs))
b = [base[r['id']] for r in rows]
if out: json.dump(rows, open(out, 'w'), default=lambda o: o.item() if hasattr(o, 'item') else str(o))
print(f'{len(rows)} cases {time.time()-t0:.0f}s params={params}')
print('base', agg(b, 'b'))
print('new ', agg(rows, 'n'))
for lab in ('FEASIBLE_1ST', 'BLOCKED_LIMIT', 'BLOCKED_WORKSPACE', 'RECONFIG_FAR'):
    rs = [r for r in rows if r['label_strict'] == lab]; bs = [base[r['id']] for r in rs]
    if rs: print(f'  strict {lab:18s} n={len(rs):4d} prog {np.mean([x["progress"] for x in bs]):.3f}->{np.mean([x["progress"] for x in rs]):.3f} '
                 f'off {np.mean([x["off"] for x in bs]):.3f}->{np.mean([x["off"] for x in rs]):.3f}')
worse = [(r['id'], round(base[r['id']]['progress'], 3), round(r['progress'], 3)) for r in rows if r['progress'] < base[r['id']]['progress'] - 0.15]
print('worse by >0.15:', len(worse), worse[:15])
if out: json.dump(rows, open(out, 'w'), default=lambda o: o.item() if hasattr(o, 'item') else str(o))
