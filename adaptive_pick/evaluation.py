"""Saving and summarising trial results."""
import csv
import os
from collections import defaultdict

from .objects import OBJECTS


def save_csv(results, path):
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    rows = [r.row() for r in results]
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)


def summary(results):
    by_obj = defaultdict(list)
    for r in results:
        by_obj[r.object].append(r)
    lines = [f"{'object':13s} {'lvl':>3s} {'n':>3s} {'recognised':>10s} {'picked':>6s} {'placed':>6s} "
             f"{'crushed':>7s} {'re-grasp':>8s} {'grip N':>6s} {'mass g':>12s}"]
    for o in OBJECTS:
        rs = by_obj.get(o.name)
        if not rs:
            continue
        masses = [r.mass_g for r in rs if r.mass_g == r.mass_g]
        mass = f"{sum(masses) / len(masses):.0f}/{rs[0].true_mass_g:.0f}" if masses else "-"
        lines.append(f"{o.name:13s} {o.level:3d} {len(rs):3d} {sum(r.predicted == r.object for r in rs):10d} "
                     f"{sum(r.picked for r in rs):6d} {sum(r.placed for r in rs):6d} {sum(r.crushed for r in rs):7d} "
                     f"{sum(r.regrasp for r in rs):8d} {sum(r.grip_n for r in rs) / len(rs):6.1f} {mass:>12s}")
    n = len(results)
    lines.append(f"total {n} trials: recognised {sum(r.predicted == r.object for r in results)}, "
                 f"picked {sum(r.picked for r in results)}, placed {sum(r.placed for r in results)}, "
                 f"crushed {sum(r.crushed for r in results)}")
    fails = defaultdict(int)
    for r in results:
        if r.failure:
            fails[r.failure] += 1
    if fails:
        lines.append("failures by stage: " + ", ".join(f"{k} {v}" for k, v in sorted(fails.items())))
    lines.append("(mass g = measured/true)")
    return "\n".join(lines)
