import json, sys
R = [json.loads(l) for l in open(sys.argv[1]) if l.startswith('{')]
for s in (0.03, 0.1, 0.3):
    rr = [r for r in R if r['s'] == s and r['dir'].startswith('w')]
    wm = max(rr, key=lambda r: r['m']['dp']); wn = max(r['nb']['dp'] for r in rr)
    print('stick', s, 'rot cmds: worst unasked translation final %.1f mm (nb %.1f) at %s %s; mean %.2f vs %.2f mm' % (
        wm['m']['dp'] * 1e3, wn * 1e3, wm['q0'], wm['dir'], 1e3 * sum(r['m']['dp'] for r in rr) / len(rr), 1e3 * sum(r['nb']['dp'] for r in rr) / len(rr)))
