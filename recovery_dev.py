"""Tune the recovery rule on development trials (seeds 6000-6299),
disjoint from the tuning, test, sweep and training seeds.

A trial that seats on its first push never runs recovery, so it is the
same under every recovery setting; only trials that needed a retry or
failed with the current rule are re-run for each setting.

    python recovery_dev.py

Writes results/recovery_dev.json.
"""
import json
import time

import numpy as np

import config
import insertion_eval as ie

E = config.INSERTION_EVAL
SEEDS = list(range(6000, 6300))
GRID = [
    dict(name="current: 4 mm back, 2 mm shift, 3 tries", retry_backoff=0.004, retry_shift=0.002, retries=3),
    dict(name="2 mm shift, 6 tries", retry_backoff=0.004, retry_shift=0.002, retries=6),
    dict(name="shrinking 2/1/0.5 mm, 3 tries", retry_backoff=0.004, retry_shift=[0.002, 0.001, 0.0005], retries=3),
    dict(name="shrinking 2/1/0.5 mm, 6 tries", retry_backoff=0.004, retry_shift=[0.002, 0.001, 0.0005], retries=6),
    dict(name="8 mm back, shrinking 2/1/0.5 mm, 6 tries", retry_backoff=0.008, retry_shift=[0.002, 0.001, 0.0005], retries=6),
    dict(name="1 mm shift, 6 tries", retry_backoff=0.004, retry_shift=0.001, retries=6),
    dict(name="8 mm back, 1 mm shift, 6 tries", retry_backoff=0.008, retry_shift=0.001, retries=6),
]


def main():
    t0 = time.time()
    base = ie.run(None, "dev", "base", "seat_check", "physics", SEEDS, params=dict(retries=E["retries"]))
    first_try = {r["seed"] for r in base if r["retries"] == 0 and r["success"]}
    rerun = [s for s in SEEDS if s not in first_try]
    print(f"{len(first_try)} of {len(SEEDS)} seat on the first push; re-running {len(rerun)} for each setting")
    out = {}
    for g in GRID:
        params = {k: v for k, v in g.items() if k != "name"}
        rows = ie.run(None, "dev", g["name"], "seat_check", "physics", rerun, params=params)
        n = len(SEEDS)
        succ = (len(first_try) + sum(r["success"] for r in rows)) / n
        fp = sum(r["false_pass"] for r in rows) / n
        ol = sum(r["over_limit"] for r in rows) / n
        cyc = np.mean([r["cycle_s"] for r in rows])
        out[g["name"]] = dict(success=succ, false_pass=fp, over_limit=ol, mean_cycle_s_of_rerun=float(cyc), params=params)
        print(f"  {g['name']:45s} success {succ:.3f}  false pass {fp:.3f}  over limit {ol:.3f}  cycle (re-run trials) {cyc:.1f} s")
    (config.RESULTS_DIR / "recovery_dev.json").write_text(json.dumps(out, indent=2))
    print(f"Done in {(time.time() - t0) / 60:.1f} min")


if __name__ == "__main__":
    main()
