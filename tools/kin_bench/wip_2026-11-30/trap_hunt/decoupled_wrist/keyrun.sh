#!/bin/bash
# usage: keyrun.sh '<params>'  -> per-case progress on the key ids
S=/tmp/claude-1000/-home-arepo--claude-spares-spare-FgABJP/e67861f7-55a2-448d-9e4c-5f4692bfac35/scratchpad
cd $S && nice -n 19 env OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 python3 trap/decoupled_wrist/subset.py trap/decoupled_wrist/fix/solver.py "$1" trap/decoupled_wrist/ids_key.json --out trap/decoupled_wrist/key.json > /dev/null 2>&1
python3 -c "
import json
n={r['id']:r for r in json.load(open('trap/decoupled_wrist/key.json'))}
b={r['id']:r for r in json.load(open('trap/res_decoupled_wrist.json'))['results']}
print(' '.join('%d:%.2f>%.2f'%(k,b[k]['progress'],n[k]['progress']) for k in n))"
