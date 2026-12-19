"""
PNAR mining with Interesting Multi-Level Minimum Supports (IMLMS) and
NSGA-II parameter optimisation.

Pipeline
  1. load / generate a binary transaction database
  2. Apriori with multi-level minimum supports ms(1..K) (frequent) and ms(0) (infrequent)
  3. IMLMS interest pruning (Eq.1 / Eq.2 of the 2013 paper, Wu et al. 2004 form)
  4. positive rules (from FIS) and negative rules (from FIS + inFIS), correlation-validated
  5. contradiction removal
  6. NSGA-II searches ms(k), ms(0), minconf, mi  ->  Pareto front

Usage
  python pnar_pipeline.py                      # synthetic demo
  python pnar_pipeline.py --data chess.dat     # FIMI/SPMF format: one transaction per line, items separated by spaces
"""
import argparse
import itertools
import math
import time
from functools import lru_cache

import numpy as np


# --------------------------------------------------------------------------- data
def load_fimi(path, max_tx=None):
    tx = []
    with open(path) as fh:
        for line in fh:
            items = line.split()
            if items:
                tx.append(set(map(int, items)))
            if max_tx and len(tx) >= max_tx:
                break
    return tx


def synthetic(n_tx=2000, n_items=18, seed=0):
    """Synthetic data with planted positive and negative dependencies."""
    rng = np.random.default_rng(seed)
    base = rng.uniform(0.15, 0.7, n_items)
    m = rng.random((n_tx, n_items)) < base
    for _ in range(6):                      # positive dependencies
        a, b = rng.choice(n_items, 2, replace=False)
        m[:, b] |= m[:, a] & (rng.random(n_tx) < 0.8)
    for _ in range(6):                      # negative dependencies (exclusion)
        a, b = rng.choice(n_items, 2, replace=False)
        m[:, b] &= ~(m[:, a] & (rng.random(n_tx) < 0.8))
    return [set(np.flatnonzero(r).tolist()) for r in m]


class DB:
    """Vertical bitmask database for fast support counting."""

    def __init__(self, transactions):
        self.n = len(transactions)
        items = sorted({i for t in transactions for i in t})
        self.items = items
        self.mask = {i: 0 for i in items}
        for tid, t in enumerate(transactions):
            for i in t:
                self.mask[i] |= 1 << tid
        self._cache = {}

    def support(self, itemset):
        key = frozenset(itemset)
        if key in self._cache:
            return self._cache[key]
        it = iter(key)
        m = self.mask[next(it)]
        for i in it:
            m &= self.mask[i]
        s = bin(m).count("1") / self.n
        self._cache[key] = s
        return s


# --------------------------------------------------------------------------- measures
def phi(sx, sy, sxy):
    d = sx * (1 - sx) * sy * (1 - sy)
    return 0.0 if d <= 0 else (sxy - sx * sy) / math.sqrt(d)


def interest(sxy, sx, sy):
    """int(X,Y) = |supp(XuY) - supp(X)supp(Y)|  (paper's definition)."""
    return abs(sxy - sx * sy)


def f_interest(s_xy, int_xy, ms, mi):
    """f = (s + int - ms - mi + 1) / (|s - ms| + |int - mi| + 1); equals 1 iff s>=ms and int>=mi."""
    return (s_xy + int_xy - ms - mi + 1) / (abs(s_xy - ms) + abs(int_xy - mi) + 1)


# --------------------------------------------------------------------------- itemset mining
def mine_itemsets(db, ms, ms0, mi, prune=True, max_len=4):
    """
    ms  : list [ms(1), ms(2), ..., ms(K)] non-increasing, all >= ms0
    ms0 : threshold for infrequent itemsets
    Returns (FIS, inFIS) dicts {frozenset: support}.
    """
    K = len(ms)
    msk = lambda k: ms[min(k, K) - 1]
    FIS, INF = {}, {}
    level = []
    for i in db.items:
        s = db.support([i])
        if s >= msk(1):
            FIS[frozenset([i])] = s
            level.append(frozenset([i]))
        elif s >= ms0:
            INF[frozenset([i])] = s
    cand_pool = [frozenset([i]) for i in db.items if db.support([i]) >= ms0]  # items that can still extend
    for k in range(2, max_len + 1):
        cands = set()
        singles = [next(iter(c)) for c in cand_pool]
        # candidates = all k-subsets whose (k-1)-subsets are all in FIS|INF (Apriori on ms0)
        prev = {s for s in list(FIS) + list(INF) if len(s) == k - 1}
        for a in prev:
            for i in singles:
                if i in a:
                    continue
                c = a | {i}
                if len(c) == k and all(frozenset(sub) in prev for sub in itertools.combinations(c, k - 1)):
                    cands.add(c)
        for c in cands:
            s = db.support(c)
            if s < ms0:
                continue
            if s >= msk(k):
                FIS[c] = s
            else:
                INF[c] = s
    if prune:
        FIS = _prune(db, FIS, lambda c: msk(len(c)), mi)
        INF = _prune(db, INF, lambda c: ms0, mi)
    return FIS, INF


def _prune(db, sets, ms_of, mi):
    keep = {}
    for c, s in sets.items():
        if len(c) == 1:
            keep[c] = s
            continue
        ok = False
        items = list(c)
        for r in range(1, len(items)):
            for x in itertools.combinations(items, r):
                X = frozenset(x)
                Y = c - X
                v = int(f_interest(s, interest(s, db.support(X), db.support(Y)), ms_of(c), mi) >= 1 - 1e-12)
                if v:
                    ok = True
                    break
            if ok:
                break
        if ok:
            keep[c] = s
    return keep


# --------------------------------------------------------------------------- rules
CFG = {"phi_min": 0.1, "max_rules": None, "ms_scale": 1.0, "phi_norm": False}   # set by the experiment harness; None = no cap


def phi_range(sx, sy):
    """Lowest and highest phi achievable for two items with supports sx, sy (the margins fix the range)."""
    eps = 1e-12
    a, b = min(sx, sy), max(sx, sy)
    pmax = math.sqrt(a * (1 - b) / max(b * (1 - a), eps)) if 0 < a and b < 1 else 0.0
    if sx + sy <= 1:
        pmin = -math.sqrt(sx * sy / max((1 - sx) * (1 - sy), eps))
    else:
        pmin = -math.sqrt((1 - sx) * (1 - sy) / max(sx * sy, eps))
    return pmin, pmax


def phi_normalised(ph, sx, sy):
    """phi divided by the largest |phi| possible in its direction, so a perfect exclusion or implication scores +-1
    even for rare items (plain phi cannot be strongly negative when both items are rare)."""
    pmin, pmax = phi_range(sx, sy)
    denom = pmax if ph > 0 else abs(pmin)
    return ph / denom if denom > 1e-12 else 0.0


def strength(r):
    """Ranking / quality score of a rule: normalised phi when --phi_norm is on, else plain phi."""
    return abs(r[7]) if CFG["phi_norm"] else abs(r[5])


def cap_rules(rules, max_rules=None):
    """Keep the max_rules strongest rules, ranked by |phi| then lift. Applied identically to every method."""
    max_rules = CFG["max_rules"] if max_rules is None else max_rules
    if not max_rules or len(rules) <= max_rules:
        return rules
    return sorted(rules, key=lambda r: (strength(r), r[6]), reverse=True)[:max_rules]


def gen_rules(db, FIS, INF, minconf, phi_min=None, lift_min=1.05, chi2_min=3.84):
    """
    PARs from FIS; NARs (X=>~Y, ~X=>Y, ~X=>~Y) from FIS and inFIS.
    A rule is kept only if: confidence >= minconf, |phi| >= phi_min,
    lift >= lift_min, and chi-square = n*phi^2 >= chi2_min (p<0.05, 1 dof).
    This blocks the trivially abundant ~X=>~Y rules over sparse items.
    With CFG['phi_norm'] the |phi| >= phi_min test uses phi normalised by its achievable range (the chi-square
    test still uses the raw phi, which is the test statistic).
    Rule tuple: (type, X, Y, support, confidence, phi, lift, normalised_phi)
    """
    phi_min = CFG["phi_min"] if phi_min is None else phi_min
    rules = []
    n = db.n
    for c, sxy in list(FIS.items()) + list(INF.items()):
        if len(c) < 2:
            continue
        items = list(c)
        is_freq = c in FIS
        for r in range(1, len(items)):
            for x in itertools.combinations(items, r):
                X = frozenset(x)
                Y = c - X
                sx, sy = db.support(X), db.support(Y)
                ph = phi(sx, sy, sxy)
                pn = phi_normalised(ph, sx, sy)
                score = abs(pn) if CFG["phi_norm"] else abs(ph)
                if score < phi_min or n * ph * ph < chi2_min:
                    continue
                if ph > 0:
                    if is_freq and sx > 0:
                        conf = sxy / sx
                        lift = conf / sy if sy > 0 else 0
                        if conf >= minconf and lift >= lift_min:
                            rules.append(("X=>Y", X, Y, sxy, conf, ph, lift, pn))
                else:
                    s_xny, s_nxy, s_nxny = sx - sxy, sy - sxy, 1 - sx - sy + sxy
                    for typ, sup, ante, cons in (("X=>~Y", s_xny, sx, 1 - sy),
                                                 ("~X=>Y", s_nxy, 1 - sx, sy),
                                                 ("~X=>~Y", s_nxny, 1 - sx, 1 - sy)):
                        if ante > 0 and cons > 0:
                            conf = sup / ante
                            lift = conf / cons
                            if conf >= minconf and lift >= lift_min:
                                rules.append((typ, X, Y, sup, conf, ph, lift, pn))
    return remove_contradictions(rules)


def remove_contradictions(rules):
    """A PAR X=>Y and a NAR X=>~Y on the same pair contradict; keep the one with larger |phi|-confidence."""
    best = {}
    for r in rules:
        typ, X, Y = r[0], r[1], r[2]
        key = (X, Y, "pos" if typ == "X=>Y" else "neg_" + typ)
        best[key] = r
    out, seen = [], set()
    for (X, Y, kind), r in best.items():
        if kind == "pos" and any((X, Y, k) in best for k in ("neg_X=>~Y",)):
            continue
        out.append(r)
    return out


# --------------------------------------------------------------------------- evaluation
def evaluate(db, ms, ms0, minconf, mi, prune=True, phi_min=None):
    t0 = time.perf_counter()
    FIS, INF = mine_itemsets(db, ms, ms0, mi, prune=prune)
    rules = gen_rules(db, FIS, INF, minconf, phi_min)
    raw = len(rules)
    rules = cap_rules(rules)
    dt = time.perf_counter() - t0
    n_pos = sum(r[0] == "X=>Y" for r in rules)
    n_neg = len(rules) - n_pos
    mean_phi = float(np.mean([abs(r[5]) for r in rules])) if rules else 0.0
    mean_phin = float(np.mean([abs(r[7]) for r in rules])) if rules else 0.0
    mean_lift = float(np.mean([r[6] for r in rules])) if rules else 0.0
    covered = {i for r in rules for i in (r[1] | r[2])}
    cov = len(covered) / max(1, len(db.items))
    return dict(FIS=len(FIS), inFIS=len(INF), rules=len(rules), rules_raw=raw, PAR=n_pos, NAR=n_neg,
                mean_abs_phi=mean_phi, mean_abs_phin=mean_phin, mean_lift=mean_lift, coverage=cov, seconds=dt)


# --------------------------------------------------------------------------- NSGA-II
def quality(r):
    """Mean rule strength of an evaluate() result, on the active scale (normalised or plain phi)."""
    return r["mean_abs_phin"] if CFG["phi_norm"] else r["mean_abs_phi"]


def run_nsga2(db, n_levels=4, pop=24, gens=12, seed=1, min_rules=10, min_nar=3, random_search=False):
    from pymoo.algorithms.moo.nsga2 import NSGA2
    from pymoo.core.problem import ElementwiseProblem
    from pymoo.optimize import minimize

    _sc = CFG["ms_scale"]
    sc = np.array([_sc, 1, 1, 1, _sc, 1, _sc])

    class P(ElementwiseProblem):
        def __init__(self):
            # x = [ms1, d2, d3, d4 (decrements as fractions), ms0, minconf, mi]
            super().__init__(n_var=n_levels + 3, n_obj=4, n_ieq_constr=2,
                             xl=np.array([0.20, 0, 0, 0, 0.02, 0.55, 0.0]) * sc,
                             xu=np.array([0.60, 1, 1, 1, 0.15, 0.95, 0.05]) * sc)

        def decode(self, x):
            ms, cur = [x[0]], x[0]
            for d in x[1:n_levels]:
                cur = max(cur * (1 - 0.5 * d), x[n_levels] + 1e-3)   # keep ms(k) >= ms(0)
                ms.append(cur)
            return ms, x[n_levels], x[n_levels + 1], x[n_levels + 2]

        def _evaluate(self, x, out, *a, **k):
            ms, ms0, mc, mi = self.decode(x)
            r = evaluate(db, ms, ms0, mc, mi)
            # minimise: -quality, -coverage, -negative-rule yield, rule count (log-scaled)
            out["G"] = [min_rules - r["rules_raw"], min_nar - r["NAR"]]   # <= 0 means feasible
            out["F"] = [-quality(r), -r["coverage"], -math.log1p(r["NAR"]), math.log1p(r["rules_raw"])]

    prob = P()
    if random_search:                      # same evaluation budget, no evolution (ablation baseline)
        from pymoo.util.nds.non_dominated_sorting import NonDominatedSorting
        rng = np.random.default_rng(seed)
        X = rng.uniform(prob.xl, prob.xu, (pop * gens, prob.n_var))
        out = prob.evaluate(X, return_as_dictionary=True)
        feas = np.where((out["G"] <= 0).all(axis=1))[0]
        if len(feas) == 0:
            return []
        nd = NonDominatedSorting().do(out["F"][feas], only_non_dominated_front=True)
        Xsel = X[feas[nd]]
    else:
        res = minimize(prob, NSGA2(pop_size=pop), ("n_gen", gens), seed=seed, verbose=False)
        if res.X is None:                  # no feasible solution found
            return []
        Xsel = np.atleast_2d(res.X)
    front = []
    for x in Xsel:
        ms, ms0, mc, mi = prob.decode(x)
        front.append((ms, ms0, mc, mi, evaluate(db, ms, ms0, mc, mi)))
    return front


# --------------------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", help="FIMI-format file")
    ap.add_argument("--max_tx", type=int, default=3000)
    ap.add_argument("--pop", type=int, default=24)
    ap.add_argument("--gens", type=int, default=12)
    a = ap.parse_args()

    tx = load_fimi(a.data, a.max_tx) if a.data else synthetic()
    db = DB(tx)
    print(f"transactions={db.n} items={len(db.items)}")

    ms, ms0, mc = [0.5, 0.4, 0.3, 0.25], 0.05, 0.7
    print("\nBaselines (same thresholds)")
    for name, prune, mi in (("MLMS", False, 0.0), ("IMLMS", True, 0.01)):
        r = evaluate(db, ms, ms0, mc, mi, prune=prune)
        print(f"{name:8s}", {k: (round(v, 4) if isinstance(v, float) else v) for k, v in r.items()})

    print("\nIMLMS + NSGA-II Pareto front")
    front = run_nsga2(db, pop=a.pop, gens=a.gens)
    for ms_, ms0_, mc_, mi_, r in front[:8]:
        print("ms=", [round(float(v), 3) for v in ms_], "ms0=", round(float(ms0_), 3),
              "minconf=", round(float(mc_), 2), "mi=", round(float(mi_), 3))
        print("   ", {k: (round(v, 4) if isinstance(v, float) else v) for k, v in r.items()})



def knee(front):
    """Pick the Pareto solution closest to the ideal point (min-max normalised objectives)."""
    if not front:
        return None
    F = np.array([[-quality(r), -r["coverage"], -math.log1p(r["NAR"]), math.log1p(r["rules_raw"])]
                  for *_, r in front])
    rng_ = F.max(0) - F.min(0)
    rng_[rng_ == 0] = 1
    d = np.linalg.norm((F - F.min(0)) / rng_, axis=1)
    return front[int(np.argmin(d))]


if __name__ == "__main__":
    main()
