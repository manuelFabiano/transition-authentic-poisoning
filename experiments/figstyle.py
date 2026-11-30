"""Shared figure style for the four computed figures.

Colour is assigned by the job a series does, fixed across every figure so a hue never changes
meaning:
  terminating variant  -> blue
  single-step variant  -> orange
  an ordered quantity inside one variant's panel (the conservatism coefficient) -> a one-hue
  ramp of that variant's own hue, light = small, dark = large.

Print figures have no hover layer, so identity never rests on colour alone: every figure carries a
legend, distinct marker shapes and selective direct labels."""
import matplotlib as mpl
import matplotlib.pyplot as plt

# --- palette (validated; see module docstring) -------------------------------------
SURFACE   = "#ffffff"  # bianco pieno: il PDF sta su pagina bianca
INK       = "#0b0b0b"   # primary
INK_2     = "#52514e"   # secondary
MUTED     = "#898781"   # axis / tick labels
GRID      = "#e1e0d9"   # hairline gridline
AXIS      = "#c3c2b7"   # baseline

TERM      = "#2a78d6"   # slot 1 — terminating variant
SINGLE    = "#eb6834"   # slot 2 — single-step variant
TERM_RAMP   = ["#6da7ec", "#1c5cab"]   # ordinal, light -> dark
SINGLE_RAMP = ["#f3a07c", "#c44a18"]

MARK = {"term": "o", "single": "s"}     # shape = secondary encoding of identity


def use_paper_style():
    mpl.rcParams.update({
        "figure.facecolor": SURFACE, "axes.facecolor": SURFACE, "savefig.facecolor": SURFACE,
        "font.family": "sans-serif",
        "font.sans-serif": ["DejaVu Sans", "Helvetica", "Arial"],
        "font.size": 9, "axes.titlesize": 10, "axes.labelsize": 9,
        "xtick.labelsize": 8.5, "ytick.labelsize": 8.5, "legend.fontsize": 8.5,
        # recessive chrome: hairline, solid, never dashed
        "axes.edgecolor": AXIS, "axes.linewidth": 0.8,
        "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.8,
        "grid.linestyle": "-", "grid.alpha": 1.0,
        "axes.axisbelow": True,
        "axes.spines.top": False, "axes.spines.right": False,
        "xtick.color": MUTED, "ytick.color": MUTED,
        "xtick.direction": "out", "ytick.direction": "out",
        "xtick.major.size": 3, "ytick.major.size": 3,
        "xtick.major.width": 0.8, "ytick.major.width": 0.8,
        "axes.labelcolor": INK_2, "text.color": INK,
        "legend.frameon": False,
        "lines.linewidth": 2.0, "lines.solid_capstyle": "round",
        "lines.markersize": 5.5,          # >= 8px at the figure's dpi
        "figure.dpi": 160, "savefig.dpi": 160, "savefig.bbox": "tight",
        "pdf.fonttype": 42, "ps.fonttype": 42,   # embed real text, not outlines
    })


def seeded_series(ax, x, per_seed, colour, marker, label, single_seed_mask=None):
    """Mean marker + min-max range line. Open marker where a point is one seed only.

    The range is drawn as a thin vertical line rather than an error bar with caps: with
    three seeds a +-sd would imply a distribution we cannot claim, while min-max is just
    what we observed, and the criterion of the paper is itself stated on the minimum.
    """
    means = [sum(v) / len(v) for v in per_seed]
    ax.plot(x, means, color=colour, zorder=3, label=label, solid_capstyle="round")
    for xi, v in zip(x, per_seed):
        if len(v) > 1:
            ax.plot([xi, xi], [min(v), max(v)], color=colour, lw=1.0, alpha=0.55, zorder=2)
    # Every marker is filled. Earlier versions drew single-seed points hollow, which the paper then
    # had to explain in three captions and two in-plot labels; the seed count is stated once in the
    # limitations instead.
    for i, xi in enumerate(x):
        ax.plot(xi, means[i], marker=marker, ms=5.2, zorder=4,
                mfc=colour, mec=colour, mew=1.5, color=colour, linestyle="none")
    return means


def label_point(ax, x, y, text, dx=0, dy=8, colour=INK_2, ha="center"):
    """Selective direct label. Text wears an ink token, never the series colour."""
    ax.annotate(text, (x, y), textcoords="offset points", xytext=(dx, dy),
                ha=ha, va="center", fontsize=8, color=colour)


def finish(fig, path_stem):
    for ext in ("pdf", "png"):
        fig.savefig(f"{path_stem}.{ext}")
    plt.close(fig)
    return f"{path_stem}.pdf"
