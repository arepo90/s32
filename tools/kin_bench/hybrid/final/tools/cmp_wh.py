import json
D='/tmp/claude-1000/-home-arepo-s32/e67861f7-55a2-448d-9e4c-5f4692bfac35/scratchpad/hybrid/'
def ld(p):
    out={}
    for l in open(p):
        try: d=json.loads(l)
        except Exception: continue
        out[(d['mode'],d['s'],d['T'],d['dir'])]=d
    return out
F=ld(D+'final/verify/out_wrist_hold.txt'); M=ld(D+'verify_operator/wrist_hold_merged.jsonl'); B=ld(D+'verify_operator/wrist_hold_base.jsonl')
for k in F:
    f,m,b=F[k],M.get(k,{}),B.get(k,{})
    print(k, 'F p%.3f j4pk %.2f tfast %s whip %.0f | M p%s j4pk %s tfast %s whip %s | B p%s j4pk %s' % (f['progress'],f['j4_peak'],f['t_first_fast'],f['whip'], m.get('progress'),m.get('j4_peak'),m.get('t_first_fast'),m.get('whip'), b.get('progress'), b.get('j4_peak')))
