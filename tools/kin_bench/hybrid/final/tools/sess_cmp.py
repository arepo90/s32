"""compare node sessions: final vs merged vs base over common seeds. python3 sess_cmp.py final.jsonl merged_files,... base_files,..."""
import json, sys
import numpy as np
def ld(files, which):
    d = {}
    for f in files.split(','):
        for l in open(f):
            if l.startswith('{'):
                r = json.loads(l)
                if r['which'] == which or which is None:
                    d[r['seed']] = r
    return d
F = ld(sys.argv[1], None); M = ld(sys.argv[2], 'merged'); B = ld(sys.argv[3], 'base')
S = sorted(set(F) & set(M) & set(B))
keys = ['progress', 'stuck', 'freezes_gt1s', 'freeze_max_s', 'off', 'qdd_max', 'jerky', 'j4_fast_small', 'viol']
print('n seeds', len(S), S[0], '-', S[-1])
for tag, D in (('final', F), ('merged', M), ('base', B)):
    print('%-7s' % tag, ' '.join('%s=%.4g' % (k, np.mean([D[s][k] for s in S])) for k in keys),
          '| <0.75: %d  worst freeze %.2f s' % (sum(D[s]['progress'] < 0.75 for s in S), max(D[s]['freeze_max_s'] for s in S)))
d = np.array([F[s]['progress'] - B[s]['progress'] for s in S]); dm = np.array([F[s]['progress'] - M[s]['progress'] for s in S])
print('final-base: better>0.05 %d worse>0.05 %d | final-merged: better>0.05 %d worse>0.05 %d' % ((d > .05).sum(), (d < -.05).sum(), (dm > .05).sum(), (dm < -.05).sum()))
