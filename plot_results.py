#!/usr/bin/env python3
"""Charts for the report: share of trials placed per object, for one or more configurations.

  python plot_results.py results/gt.csv results/yolo.csv results/fixed_1N.csv
"""
import argparse
import csv
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from adaptive_pick.objects import OBJECTS

COLOURS = ["#257de0", "#f47230", "#00b894"]          # fixed order: first file, second, third
TEXT, GRID = "#191919", "#e6e6e6"


def load(path):
    with open(path) as f:
        rows = list(csv.DictReader(f))
    for r in rows:
        for k in ("picked", "placed", "crushed", "regrasp"):
            r[k] = r[k] == "True"
    return rows


def rate(rows, key):
    return 100 * sum(r[key] for r in rows) / len(rows) if rows else float("nan")


def style(ax):
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(GRID)
    ax.tick_params(colors=TEXT)
    ax.xaxis.grid(True, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)


def per_object_chart(runs, out):
    names = [o.name for o in OBJECTS if any(r["object"] == o.name for rows in runs.values() for r in rows)]
    n = len(runs)
    height = 0.8 / n
    fig, ax = plt.subplots(figsize=(8, 0.55 * len(names) + 1.2), dpi=150)
    for k, (label, rows) in enumerate(runs.items()):
        labelled = False
        for j, name in enumerate(names):
            sub = [r for r in rows if r["object"] == name]
            if not sub:
                continue
            v = rate(sub, "placed")
            y = j + (k - (n - 1) / 2) * height
            ax.barh(y, v, height=height - 0.04, color=COLOURS[k], label=None if labelled else label)
            labelled = True
            ax.text(v + 1, y, f"{v:.0f}%", va="center", fontsize=7, color=TEXT)
    ax.set_yticks(range(len(names)), [f"{n_} (L{next(o.level for o in OBJECTS if o.name == n_)})" for n_ in names])
    ax.invert_yaxis()
    ax.set_xlim(0, 110)
    ax.set_xlabel("trials picked and placed (%)", color=TEXT)
    ax.set_title("Pick-and-place success per object", color=TEXT, loc="left", pad=22)
    style(ax)
    if n > 1:
        ax.legend(frameon=False, loc="lower left", bbox_to_anchor=(0, 1.02), ncol=n, fontsize=8)
    fig.tight_layout()
    fig.savefig(out)
    plt.close(fig)


def overview_chart(runs, out):
    metrics = [("recognised", lambda rs: 100 * sum(r["predicted"] == r["object"] for r in rs) / len(rs)),
               ("picked", lambda rs: rate(rs, "picked")),
               ("placed", lambda rs: rate(rs, "placed")),
               ("crushed", lambda rs: rate(rs, "crushed"))]
    n = len(runs)
    height = 0.8 / n
    fig, ax = plt.subplots(figsize=(8, 3.2), dpi=150)
    for k, (label, rows) in enumerate(runs.items()):
        for j, (_, fn) in enumerate(metrics):
            v = fn(rows)
            y = j + (k - (n - 1) / 2) * height
            ax.barh(y, v, height=height - 0.04, color=COLOURS[k], label=label if j == 0 else None)
            ax.text(v + 1, y, f"{v:.0f}%", va="center", fontsize=7, color=TEXT)
    ax.set_yticks(range(len(metrics)), [m for m, _ in metrics])
    ax.invert_yaxis()
    ax.set_xlim(0, 110)
    ax.set_xlabel("share of trials (%)", color=TEXT)
    total = ", ".join(f"{label}: {len(rows)} trials" for label, rows in runs.items())
    ax.set_title(f"Outcome by configuration ({total})", color=TEXT, loc="left", fontsize=10, pad=22)
    style(ax)
    if n > 1:
        ax.legend(frameon=False, loc="lower left", bbox_to_anchor=(0, 1.02), ncol=n, fontsize=8)
    fig.tight_layout()
    fig.savefig(out)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("csv", nargs="+", help="up to three result files from run_trials.py")
    ap.add_argument("--out", default="results")
    args = ap.parse_args()
    if len(args.csv) > 3:
        raise SystemExit("compare at most three configurations per chart")
    runs = {os.path.splitext(os.path.basename(p))[0]: load(p) for p in args.csv}
    os.makedirs(args.out, exist_ok=True)
    per_object_chart(runs, os.path.join(args.out, "success_per_object.png"))
    overview_chart(runs, os.path.join(args.out, "outcome_overview.png"))
    print("saved:", os.path.join(args.out, "success_per_object.png"), "and outcome_overview.png")


if __name__ == "__main__":
    main()
