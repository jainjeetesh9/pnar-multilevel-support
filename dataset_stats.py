"""
Dataset statistics for Section 4 of the paper (transactions, items, average length, density).

Uses the same loading and filtering as pnar_experiments.py, so the numbers describe exactly what the
experiments ran on. Keep this file in the same folder as pnar_pipeline.py.

  python dataset_stats.py .\\fimi\\chess.dat 3000 40
  python dataset_stats.py .\\fimi\\mushroom.dat 3000 40
  python dataset_stats.py .\\fimi_retail\\retail.dat 20000 40

Arguments: file, max_tx (default 3000), top_items (default 40; 0 keeps all items).
Density = average transaction length / number of items (the fraction of items present in a typical transaction).
"""
import sys
from collections import Counter

import pnar_pipeline as P


def describe(tx):
    items = {i for t in tx for i in t}
    lengths = [len(t) for t in tx]
    avg = sum(lengths) / max(1, len(lengths))
    return len(tx), len(items), avg, avg / max(1, len(items))


def main():
    if len(sys.argv) < 2:
        print(__doc__)
        return
    path = sys.argv[1]
    max_tx = int(sys.argv[2]) if len(sys.argv) > 2 else 3000
    top = int(sys.argv[3]) if len(sys.argv) > 3 else 40

    tx = P.load_fimi(path, max_tx)
    n, k, avg, dens = describe(tx)
    print(f"{path}")
    print(f"  as read (first {max_tx} transactions): {n} transactions, {k} items, "
          f"average length {avg:.1f}, density {dens:.3f}")
    if top:
        keep = {i for i, _ in Counter(i for t in tx for i in t).most_common(top)}
        tx = [t & keep for t in tx]
        n, k, avg, dens = describe(tx)
        print(f"  after keeping the {top} most frequent items: {n} transactions, {k} items, "
              f"average length {avg:.1f}, density {dens:.3f}")
        empty = sum(1 for t in tx if not t)
        if empty:
            print(f"  note: {empty} transactions became empty after filtering")


if __name__ == "__main__":
    main()
