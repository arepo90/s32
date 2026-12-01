#!/usr/bin/env python3
"""Robustness sweep: many random start configs x short random stick input.

    python3 sweep.py path/to/solver.py [--n 150] [--seed 5] [--params '{}'] [--json out.json]

Aggregates the run.py metrics over N episodes (4 s each, random q0 uniformly
inside the joint limits with a 0.05 rad margin). Reports failure counts and
progress/off distributions — a solver that only shines on curated scenarios shows up here.
"""

import argparse
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from kin import ArmKin  # noqa: E402
import run  # noqa: E402
import scenarios  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('solver')
    ap.add_argument('--n', type=int, default=150)
    ap.add_argument('--seed', type=int, default=5)
    ap.add_argument('--params', default='{}')
    ap.add_argument('--json', default='')
    a = ap.parse_args()
    kin = ArmKin()
    mod = run.load_solver(a.solver)
    rng = np.random.default_rng(a.seed)
    params = json.loads(a.params)
    eps = []
    for i in range(a.n):
        q0 = rng.uniform(kin.lower + 0.05, kin.upper - 0.05)
        sc = dict(q0=q0, segs=scenarios.random_segs(10_000 + a.seed * 1000 + i, 4.0, 1.0))
        eps.append(run.run_scenario(mod, kin, sc, params))
    P = np.array([e['progress'] for e in eps])
    Of = np.array([e['off'] for e in eps])
    agg = dict(
        n=a.n,
        nan=int(sum(e['nan'] for e in eps)),
        episodes_with_lim_viol=int(sum(e['lim_viol'] > 0 for e in eps)),
        episodes_with_vel_viol=int(sum(e['vel_viol'] > 0 for e in eps)),
        progress_mean=float(P.mean()), progress_p10=float(np.percentile(P, 10)), progress_min=float(P.min()),
        off_mean=float(Of.mean()), off_p90=float(np.percentile(Of, 90)), off_max=float(Of.max()),
        stuck_mean=float(np.mean([e['stuck'] for e in eps])),
        drift_max=float(max(e['drift'] for e in eps)),
        qdd_pk_p90=float(np.percentile([e['qdd_pk'] for e in eps], 90)),
        jerky_total=int(sum(e['jerky'] for e in eps)),
        ms_p99_max=float(max(e['ms_p99'] or 0 for e in eps)),
    )
    print(json.dumps(agg, indent=1))
    if a.json:
        with open(a.json, 'w') as f:
            json.dump(dict(aggregate=agg, episodes=[{k: v for k, v in e.items() if k != 'segments'} for e in eps]),
                      f, indent=1)


if __name__ == '__main__':
    main()
