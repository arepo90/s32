import json, sys, collections
a = {r['id']: r for r in json.load(open(sys.argv[1]))['results']}
b = {r['id']: r for r in json.load(open(sys.argv[2]))['results']}
ids = sorted(set(a) & set(b))
by = collections.defaultdict(list)
for i in ids:
    by[a[i]['cat']].append((a[i]['progress'], b[i]['progress'], a[i]['off'], b[i]['off']))
for c, v in sorted(by.items()):
    import numpy as np
    v = np.array(v)
    print('%-14s n=%4d prog %.3f -> %.3f  off %.3f -> %.3f' % (c, len(v), v[:, 0].mean(), v[:, 1].mean(), v[:, 2].mean(), v[:, 3].mean()))
d = sorted(ids, key=lambda i: b[i]['progress'] - a[i]['progress'])
print('worst deltas:')
for i in d[:int(sys.argv[3]) if len(sys.argv) > 3 else 12]:
    print(i, a[i]['cat'], a[i]['cmd'], a[i]['label'], 'prog %.3f -> %.3f off %.3f -> %.3f' % (a[i]['progress'], b[i]['progress'], a[i]['off'], b[i]['off']))
print('best deltas:')
for i in d[-8:]:
    print(i, a[i]['cat'], a[i]['cmd'], a[i]['label'], 'prog %.3f -> %.3f off %.3f -> %.3f' % (a[i]['progress'], b[i]['progress'], a[i]['off'], b[i]['off']))
