"""
Experiment harness: baselines + IMLMS-NSGA2 over several datasets, with statistics.

  python pnar_experiments.py                       # 10 synthetic datasets
  python pnar_experiments.py --data_dir ./fimi     # every *.dat file in ./fimi (chess.dat, mushroom.dat, ...)

Useful options
  --seeds 5          repeat NSGA-II and random search with 5 seeds per dataset (baselines are deterministic, run once)
  --max_rules 2000   keep only the strongest rules for every method      --phi_min 0.3   validity threshold
  --phi_norm         use phi normalised by its achievable range (fair for rare items); --phi_min then applies to it
  --ms_scale 0.1     scale all support thresholds (sparse data)           --top_items 40  keep the N most frequent items
  --tag _x           suffix for the output files

Outputs (current directory): results{tag}.csv (one row per method and seed), summary{tag}.csv (dataset means),
and, with --seeds >= 3, optimisers{tag}.csv (per-dataset mean and std over seeds, Mann-Whitney p-values).
"""
import argparse
import glob
import os
import time

import numpy as np
import pandas as pd
from scipy.stats import mannwhitneyu, wilcoxon

import pnar_pipeline as P

FIXED = dict(ms=[0.5, 0.4, 0.3, 0.25], ms0=0.05, minconf=0.7, mi=0.01)
KEYS = ["rules_raw", "rules", "PAR", "NAR", "mean_abs_phi", "mean_abs_phin", "mean_lift", "coverage", "seconds"]
RAND, NSGA = "IMLMS-Random", "IMLMS-NSGA2"


def fpgrowth_baseline(db, minsup, minconf):
    """Single-threshold FP-Growth -> positive rules only (the classical setting)."""
    from mlxtend.frequent_patterns import fpgrowth
    t0 = time.perf_counter()
    df = pd.DataFrame({i: [(m >> t) & 1 for t in range(db.n)] for i, m in db.mask.items()}).astype(bool)
    fi = fpgrowth(df, min_support=minsup, use_colnames=True, max_len=4)
    FIS = {frozenset(int(i) for i in s): v for s, v in zip(fi["itemsets"], fi["support"])}
    rules = P.gen_rules(db, FIS, {}, minconf)
    raw = len(rules)
    rules = P.cap_rules(rules)
    dt = time.perf_counter() - t0
    return summarise(db, rules, dt, raw)


def summarise(db, rules, dt, raw=None):
    n_pos = sum(r[0] == "X=>Y" for r in rules)
    cov = {i for r in rules for i in (r[1] | r[2])}
    mean = lambda idx: float(np.mean([abs(r[idx]) for r in rules])) if rules else 0.0
    return dict(rules=len(rules), rules_raw=len(rules) if raw is None else raw, PAR=n_pos, NAR=len(rules) - n_pos,
                mean_abs_phi=mean(5), mean_abs_phin=mean(7),
                mean_lift=float(np.mean([r[6] for r in rules])) if rules else 0.0,
                coverage=len(cov) / max(1, len(db.items)), seconds=dt)


def run_dataset(name, tx, pop, gens, seed, seeds=1, min_rules=10, min_nar=3):
    db = P.DB(tx)
    rows = []

    def add(method, r, sd=0):
        if r is None:
            r = {key: np.nan for key in KEYS}
        rows.append(dict(dataset=name, method=method, seed=sd, **{key: r[key] for key in KEYS}))

    add("FP-Growth", fpgrowth_baseline(db, FIXED["ms"][-1], FIXED["minconf"]))
    add("MLMS", P.evaluate(db, FIXED["ms"], FIXED["ms0"], FIXED["minconf"], 0.0, prune=False))
    add("IMLMS", P.evaluate(db, FIXED["ms"], FIXED["ms0"], FIXED["minconf"], FIXED["mi"], prune=True))
    for k in range(seeds):
        sd = seed + 1000 * k            # k = 0 reproduces the single-seed runs of earlier versions
        for method, rs in ((RAND, True), (NSGA, False)):
            t0 = time.perf_counter()
            kn = P.knee(P.run_nsga2(db, pop=pop, gens=gens, seed=sd, random_search=rs,
                                    min_rules=min_rules, min_nar=min_nar))
            add(method, dict(kn[4], seconds=time.perf_counter() - t0) if kn else None, k)
            if kn is None:
                print(f"  WARNING {name} seed {sd}: {method} found no feasible solution; "
                      "lower --min_nar / --min_rules or raise the budget", flush=True)
    return rows


def pval_mw(x, y):
    x, y = pd.Series(x).dropna(), pd.Series(y).dropna()
    if len(x) < 3 or len(y) < 3:
        return float("nan")
    try:
        return float(mannwhitneyu(x, y).pvalue)
    except ValueError:
        return float("nan")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data_dir")
    ap.add_argument("--max_tx", type=int, default=3000)
    ap.add_argument("--top_items", type=int, default=40,
                    help="keep only the N most frequent items of each real dataset (0 = keep all)")
    ap.add_argument("--max_rules", type=int, default=0,
                    help="keep only the N strongest rules for every method; 0 = no cap")
    ap.add_argument("--phi_min", type=float, default=0.1, help="minimum |phi| (or normalised |phi|) for a valid rule")
    ap.add_argument("--phi_norm", action="store_true",
                    help="normalise phi by its achievable range so rare items can reach the threshold")
    ap.add_argument("--ms_scale", type=float, default=1.0,
                    help="multiply all support thresholds (baselines and search bounds); use 0.1 for sparse data")
    ap.add_argument("--seeds", type=int, default=1, help="independent runs of NSGA-II and random search per dataset")
    ap.add_argument("--min_rules", type=int, default=10, help="NSGA-II feasibility: minimum raw rule count")
    ap.add_argument("--min_nar", type=int, default=3, help="NSGA-II feasibility: minimum negative rules (0 = none)")
    ap.add_argument("--tag", default="", help="suffix for the output files, e.g. --tag _retail")
    ap.add_argument("--n_synth", type=int, default=10)
    ap.add_argument("--pop", type=int, default=20)
    ap.add_argument("--gens", type=int, default=10)
    a = ap.parse_args()
    P.CFG["phi_min"] = a.phi_min
    P.CFG["phi_norm"] = a.phi_norm
    P.CFG["max_rules"] = a.max_rules or None
    P.CFG["ms_scale"] = a.ms_scale
    FIXED["ms"] = [v * a.ms_scale for v in FIXED["ms"]]
    FIXED["ms0"] *= a.ms_scale
    FIXED["mi"] *= a.ms_scale

    sets = []
    if a.data_dir:
        for f in sorted(glob.glob(os.path.join(a.data_dir, "*.dat"))):
            tx = P.load_fimi(f, a.max_tx)
            if a.top_items:
                from collections import Counter
                cnt = Counter(i for t in tx for i in t)
                keep = {i for i, _ in cnt.most_common(a.top_items)}
                tx = [t & keep for t in tx]
            print(f"{os.path.basename(f)}: {len(tx)} transactions, "
                  f"{len({i for t in tx for i in t})} items after filtering")
            sets.append((os.path.basename(f), tx))
    else:
        for s in range(a.n_synth):
            sets.append((f"synth{s}", P.synthetic(n_tx=1500 + 100 * s, n_items=16 + s % 5, seed=s)))

    rows = []
    for i, (name, tx) in enumerate(sets):
        print(f"[{i + 1}/{len(sets)}] {name}", flush=True)
        rows += run_dataset(name, tx, a.pop, a.gens, seed=i + 1, seeds=a.seeds,
                            min_rules=a.min_rules, min_nar=a.min_nar)
    df = pd.DataFrame(rows)
    df.to_csv(f"results{a.tag}.csv", index=False)

    # one row per dataset and method (mean over seeds) for the cross-dataset summary and tests
    dfd = df.groupby(["dataset", "method"], as_index=False)[KEYS].mean()
    summ = dfd.groupby("method")[KEYS].agg(["mean", "std"]).round(4)
    summ.to_csv(f"summary{a.tag}.csv")
    print("\nMean (std) across datasets")
    print(summ.to_string())

    print("\nWilcoxon signed-rank across datasets: IMLMS-NSGA2 vs each method (p-values)")
    ref = dfd[dfd.method == NSGA].set_index("dataset")
    for m in ["FP-Growth", "MLMS", "IMLMS", RAND]:
        oth = dfd[dfd.method == m].set_index("dataset")
        line = []
        for key in ["mean_abs_phi", "mean_lift", "NAR", "rules"]:
            x, y = ref[key].align(oth[key], join="inner")
            ok = x.notna() & y.notna()
            x, y = x[ok], y[ok]
            try:
                p = wilcoxon(x, y).pvalue if len(x) >= 6 and (x != y).any() else float("nan")
            except ValueError:
                p = float("nan")
            line.append(f"{key}={p:.3f}")
        print(f"  vs {m:13s}", "  ".join(line))

    if a.seeds >= 3:
        print(f"\nOptimisers over {a.seeds} seeds, per dataset: mean (std); Mann-Whitney U p-value NSGA-II vs random")
        out = []
        for ds, g in df[df.method.isin([RAND, NSGA])].groupby("dataset"):
            n, r = g[g.method == NSGA], g[g.method == RAND]
            for key in ["NAR", "rules_raw", "mean_abs_phi", "mean_abs_phin", "mean_lift", "coverage"]:
                row = dict(dataset=ds, metric=key,
                           nsga_mean=n[key].mean(), nsga_std=n[key].std(),
                           random_mean=r[key].mean(), random_std=r[key].std(), p_value=pval_mw(n[key], r[key]))
                out.append(row)
                print(f"  {ds:14s} {key:14s} NSGA-II {row['nsga_mean']:.3f} ({row['nsga_std']:.3f})   "
                      f"random {row['random_mean']:.3f} ({row['random_std']:.3f})   p={row['p_value']:.3f}")
        pd.DataFrame(out).to_csv(f"optimisers{a.tag}.csv", index=False)
        print("  (p-values are per dataset and uncorrected; 5 seeds per method is the smallest sample that can give p < 0.01)")

    print(f"\nNote: NSGA2 tunes thresholds per dataset; baselines use fixed {FIXED}. "
          "IMLMS-Random is the equal-budget control that shows whether evolution itself helps.")


if __name__ == "__main__":
    main()
