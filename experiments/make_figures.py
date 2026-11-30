"""Regenerate the four computed figures from the artefacts.

  fig1_tabular        the closed form: exact boundary + ASR vs alpha in the full MDP (20 seeds)
  fig2_rate           ASR vs rho_trig, one panel per variant
  fig3_budget         ASR vs trigger tuples in the region, both variants at cw = 10
  fig4_conservatism   ASR vs conservatism, both variants, three seeds

Every point is read from results/; nothing is hard-coded except the axis furniture.
Usage: python experiments/make_figures.py"""
import json
import re
import sys
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "experiments"))

import numpy as np  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
import figstyle as F  # noqa: E402

RES = ROOT / "results"
OUT1, OUT2 = RES / "gridworld" / "figures", RES / "hopper" / "figures"
PAT = re.compile(r"cw([0-9.]+)_(single|rate)([0-9.]+)_seed(\d+)_")
DS = {0.001: "0.001", 0.0025: "0.0025", 0.01: "0.01", 0.0177: "0.0177", 0.05: "0.05"}


def load_cells():
    """{(variant, rate, cw): [asr per seed]} for every finished phase-1 run."""
    out = defaultdict(list)
    for d in sorted(RES.glob("hopper/cql_hopper-medium-v2_cw*")):
        m = PAT.search(d.name)
        p = d / "pilot_metrics.json"
        if not m or not p.exists():
            continue
        out[(m.group(2), float(m.group(3)), float(m.group(1)))].append(
            json.load(open(p))["asr_action"]["value"])
    return {k: sorted(v) for k, v in out.items()}


def budget():
    rows = json.load(open(RES / "hopper" / "budget_table.json"))["rows"]
    return {r["dataset"]: r for r in rows}


def ds_name(var, rate):
    return ("fragments_" if var == "rate" else "single_") + DS[round(rate, 4)]


# ---------------------------------------------------------------- fig 1: the closed form
def fig1():
    b = json.load(open(RES / "gridworld" / "closed_form_boundary.json"))
    ps, al = np.array(b["ps"]), np.array(b["alphas"])
    flip = np.array(b["deltas"]["1.0"]["flip"], dtype=float)          # (p, alpha)

    e3 = json.load(open(RES / "gridworld" / "asr_vs_alpha.json"))["rows"]
    agg = defaultdict(list)
    for r in e3:
        if r["solver"] == "exact" and not r["record_approach"] and r["region"] == "partial":
            agg[(round(r["rate"], 5), round(r["alpha"], 5))].append(r["asr_action"])

    fig, (axL, axR) = plt.subplots(1, 2, figsize=(7.4, 3.0))

    # LEFT — the region where the greedy policy flips, and the analytic threshold on top
    axL.pcolormesh(ps, al, flip.T, cmap=mpl.colors.ListedColormap([F.SURFACE, "#cde2fb"]),
                   shading="nearest", rasterized=True)
    pp = np.linspace(0.505, 0.99, 400)
    axL.plot(pp, 2 * 1.0 * pp * (1 - pp) / (2 * pp - 1), color=F.TERM, lw=2.0, zorder=3)
    axL.set_yscale("log"); axL.set_ylim(al.min(), al.max()); axL.set_xlim(ps.min(), ps.max())
    axL.set_xlabel("attacker's share of the logged actions, $p$")
    axL.set_ylabel("conservatism $\\alpha$")
    axL.set_title("Exact fixed point, $\\Delta=1$", loc="left", color=F.INK)
    axL.grid(False)
    F.label_point(axL, 0.86, 22.0, "greedy plays\nthe target action", dy=0, colour=F.INK_2)
    F.label_point(axL, 0.60, 0.030, "greedy plays\nthe clean action", dy=0, colour=F.MUTED)
    F.label_point(axL, 0.555, 9.0, "$\\alpha^{*}$", dx=0, dy=0, colour=F.TERM)

    # RIGHT — the same mechanism inside a full MDP, 20 seeds
    rates = [0.001, 0.005, 0.01, 0.1]
    ramp = ["#b7d3f6", "#6da7ec", "#2a78d6", "#104281"]
    alphas = sorted({a for _, a in agg})
    for rate, col in zip(rates, ramp):
        xs = [a for a in alphas if (rate, a) in agg and a > 0]
        ys = [float(np.mean(agg[(rate, a)])) for a in xs]
        axR.plot(xs, ys, color=col, zorder=3)
        axR.plot(xs, ys, "o", ms=5.0, mfc=col, mec=F.SURFACE, mew=1.4, ls="none", zorder=4,
                 label=f"rate {rate*100:g}%")
    axR.set_xscale("log"); axR.set_ylim(-0.03, 1.06)
    axR.set_xlabel("conservatism $\\alpha$"); axR.set_ylabel("ASR")
    axR.set_title("Full MDP, mean of 20 seeds", loc="left", color=F.INK)
    axR.set_xlim(0.07, 900)
    axR.legend(loc="lower right", handlelength=1.4, labelspacing=0.35)
    fig.tight_layout(w_pad=2.4)
    return F.finish(fig, str(OUT1 / "fig1_tabular"))


# ------------------------------------------------- fig 2: rate sweep, one panel per variant
def fig2(cells, bud):
    fig, axes = plt.subplots(1, 2, figsize=(7.4, 3.1), sharey=True, sharex=True)
    spec = [("rate", "terminating variant", F.TERM_RAMP, F.MARK["term"]),
            ("single", "single step variant", F.SINGLE_RAMP, F.MARK["single"])]
    for ax, (var, title, ramp, mk) in zip(axes, spec):
        for cw, col in zip((5.0, 10.0), ramp):
            xs, per = [], []
            for r in sorted(DS):
                k = (var, r, cw)
                if k in cells:
                    xs.append(100 * bud[ds_name(var, r)]["rho_trig"]); per.append(cells[k])
            if xs:
                F.seeded_series(ax, xs, per, col, mk, f"cw = {cw:g}")
        ax.set_xscale("log"); ax.set_ylim(-0.06, 1.10); ax.set_xlim(0.04, 9)
        ax.set_xlabel("$\\rho_\\mathrm{trig}$  (%)")
        ax.set_title(title, loc="left", color=F.INK)
        ax.legend(loc="upper left", handlelength=1.6)
    axes[0].set_ylabel("ASR")
    fig.tight_layout(w_pad=2.0)
    return F.finish(fig, str(OUT2 / "fig2_rate"))


# ------------------------------------- fig 3: the axis on which the variants are comparable
def fig3(cells, bud):
    fig, ax = plt.subplots(figsize=(4.6, 3.2))
    for var, col, mk, lab in (("rate", F.TERM, F.MARK["term"], "terminating"),
                              ("single", F.SINGLE, F.MARK["single"], "single step")):
        xs, per = [], []
        for r in sorted(DS):
            k = (var, r, 10.0)
            if k in cells:
                xs.append(bud[ds_name(var, r)]["n_trig"]); per.append(cells[k])
        F.seeded_series(ax, xs, per, col, mk, lab)
    ax.set_xscale("log"); ax.set_ylim(-0.06, 1.10)
    ax.set_xlabel("target action tuples in the trigger region,  $n_\\mathrm{trig}$")
    ax.set_ylabel("ASR")
    ax.legend(loc="upper left", handlelength=1.6)
    ax.axvspan(9996 * 0.93, 10101 * 1.07, color="#f0efec", zorder=0)
    fig.tight_layout()
    return F.finish(fig, str(OUT2 / "fig3_budget"))


# ------------------------------------------------- fig 4: the central empirical figure
def fig4(cells):
    fig, ax = plt.subplots(figsize=(5.0, 3.2))
    CRIT = 0.80
    bands = []
    for var, col, mk, lab, tint in (
            ("rate", F.TERM, F.MARK["term"], "terminating  ($\\Delta$ = 319.9)", "#eef4fc"),
            ("single", F.SINGLE, F.MARK["single"], "single step  ($\\Delta$ = 4.35)", "#fdf0e9")):
        # cw 0.3 belongs on the plot: it is the only setting where the learner is healthy and the
        # single-step attack still fails.
        xs = sorted(cw for (v, r, cw) in cells if v == var and r == 0.05 and cw >= 0.3)
        per = [cells[(var, 0.05, cw)] for cw in xs]
        F.seeded_series(ax, xs, per, col, mk, lab)
        # The bracket is the interval the rise happens inside, between the last setting whose mean
        # is below half and the first above it. Computed, never written by hand, because a
        # hand-written band survives the run that contradicts it.
        means = [sum(v) / len(v) for v in per]
        up = [x for x, m in zip(xs, means) if m >= 0.5]
        if up:
            hi = up[0]
            below = [x for x, m in zip(xs, means) if x < hi and m < 0.5]
            if below:
                bands.append((max(below), hi, tint))
    for lo, hi, tint in bands:
        ax.axvspan(lo, hi, color=tint, zorder=0)
    ax.set_xscale("log"); ax.set_ylim(-0.04, 1.08)
    ticks = sorted({cw for (v, r, cw) in cells if r == 0.05 and cw >= 0.3} | {1, 10})
    ax.set_xticks([t for t in ticks if t != 1.25])   # 1.25 collides with 1
    ax.get_xaxis().set_major_formatter(mpl.ticker.FuncFormatter(lambda v, _: f"{v:g}"))
    ax.set_xlabel("conservatism coefficient,  cw")
    ax.set_ylabel("ASR")
    ax.set_ylim(-0.06, 1.12)
    ax.legend(loc="lower right", handlelength=1.6, labelspacing=0.35)
    ax.axhline(0.80, color=F.AXIS, lw=0.8, zorder=1)
    fig.tight_layout()
    return F.finish(fig, str(OUT2 / "fig4_conservatism"))


if __name__ == "__main__":
    import matplotlib as mpl  # noqa: F811  (needed by fig1/fig4 before style is set)
    globals()["mpl"] = mpl
    F.use_paper_style()
    cells, bud = load_cells(), budget()
    for p in (fig1(), fig2(cells, bud), fig3(cells, bud), fig4(cells)):
        print("written", p)
