"""Figures for the main README (Concrete case study).

Reads only tools/reports/summary/concrete.json (written by build_summary.py); no model is re-run.

    python readme_figures.py ../.. [dataset]      ->  docs/figures/<dataset>/*.png
"""
import json
import math
import os
import statistics as st
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap, TwoSlopeNorm

repo = sys.argv[1] if len(sys.argv) > 1 else "../.."
ds = sys.argv[2] if len(sys.argv) > 2 else "concrete"
d = json.load(open(os.path.join(repo, "tools/reports/summary", f"{ds}.json")))
out = os.path.join(repo, "docs/figures", ds)
os.makedirs(out, exist_ok=True)

# ---- palette (validated: slots 1-3 pass all-pairs CVD in light mode) ----
BLUE, ORANGE, AQUA = "#257de0", "#f47230", "#00b894"
RED = "#ec4647"
INK, INK2, GRID, AXIS = "#191919", "#666666", "#e7e7e7", "#c2c2c2"
plt.rcParams.update({
    "font.family": ["Helvetica Neue", "Arial", "DejaVu Sans"], "font.size": 10,
    "axes.edgecolor": AXIS, "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK2,
    "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "grid.color": GRID,
    "grid.linewidth": 0.8, "axes.axisbelow": True, "axes.titlesize": 12, "axes.titleweight": "bold",
    "axes.titlecolor": INK, "axes.titlelocation": "left", "savefig.dpi": 200, "savefig.bbox": "tight",
    "figure.facecolor": "white",
})

n_test = d["data"]["n_test"]
THR = 0.9 - 1.645 * math.sqrt(0.09 / n_test)
MODELS = ["XGBoost", "LightGBM", "CatBoost", "GPBoost", "HistGB", "GradientBoosting", "NGBoost", "PGBM", "TabNet"]
NAME = {"HistGB": "HistGradientBoosting"}
nm = lambda m: NAME.get(m, m)


def subtitle(ax, text):
    ax.text(0, 1.02, text, transform=ax.transAxes, color=INK2, fontsize=9, va="bottom")


def save(fig, name):
    fig.savefig(os.path.join(out, name))
    plt.close(fig)
    print("wrote", os.path.join(out, name))


def conformal(m):
    """Two-sided conformal intervals of one regressor: {method: (coverage, width, ranked)}."""
    r = {k: (v["coverage"], v["width"], True) for k, v in d["mapie_puncc"][m].items()}
    for k, v in d["nexcp_online"][m].items():
        if k == "EXTREME CP":
            continue
        r[k] = (v["coverage"], v["width"], not v.get("note"))
    return r


def median_valid_width(m):
    return st.median(w for c, w, ok in conformal(m).values() if ok and c >= THR)


# ---- 1. point accuracy ----
T = d["tuning"]
order = sorted(T, key=lambda m: T[m]["test_rmse"], reverse=True)
fig, ax = plt.subplots(figsize=(7, 4))
vals = [T[m]["test_rmse"] for m in order]
ax.barh([nm(m) for m in order], vals, color=BLUE, height=0.6)
for i, v in enumerate(vals):
    ax.text(v + 0.08, i, f"{v:.2f}", va="center", color=INK, fontsize=9)
ax.set_xlabel("Test RMSE (MPa) — lower is better")
ax.grid(axis="y", visible=False)
ax.set_xlim(0, max(vals) * 1.12)
ax.set_title("1. How accurate is each regressor?", pad=22)
subtitle(ax, f"Point prediction error on the {n_test} Concrete test mixes")
save(fig, "fig1_point_accuracy.png")

# ---- 2. interval width per regressor (20 conformal methods) ----
order = sorted(MODELS, key=median_valid_width, reverse=True)
CLIP = 40
fig, ax = plt.subplots(figsize=(8, 4.6))
for i, m in enumerate(order):
    pts = [(c, w) for c, w, ok in conformal(m).values() if ok]
    for c, w in pts:
        valid = c >= THR
        x = min(w, CLIP)
        ax.scatter(x, i, s=34, facecolor=BLUE if valid else "white", edgecolor=BLUE if valid else RED,
                   linewidth=1.4, alpha=0.55 if valid else 1, zorder=3)
    over = sorted(w for c, w in pts if w > CLIP)
    if over:
        ax.annotate(", ".join(f"{w:.0f}" for w in over) + " →", (CLIP, i), xytext=(-2, 9),
                    textcoords="offset points", fontsize=8, color=INK2, ha="right")
    med = median_valid_width(m)
    ax.plot([med, med], [i - 0.32, i + 0.32], color=INK, lw=2.2, zorder=4)
    ax.text(CLIP + 4.5, i, f"{med:.1f}", va="center", color=INK, fontsize=9, fontweight="bold")
ax.text(CLIP + 4.5, len(order) - 0.35, "median", color=INK2, fontsize=8)
ax.set_yticks(range(len(order)), [nm(m) for m in order])
ax.set_xlim(5, CLIP + 2)
ax.set_xlabel("Width of the 90% interval (MPa) — narrower is better")
ax.grid(axis="y", visible=False)
ax.scatter([], [], s=34, color=BLUE, alpha=0.55, label="one conformal method (valid)")
ax.scatter([], [], s=34, facecolor="white", edgecolor=RED, linewidth=1.4, label="invalid (coverage < 84.9%)")
ax.plot([], [], color=INK, lw=2.2, label="median of valid methods")
ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.16), ncol=3, frameon=False, fontsize=8.5)
ax.set_title("2. How wide are the intervals each regressor gives?", pad=22)
subtitle(ax, "Each dot is one of 20 conformal methods wrapped around that regressor")
save(fig, "fig2_interval_width_by_model.png")

# ---- 3. which regressor is narrowest, method by method ----
methods = [k for k in conformal("LightGBM") if conformal("LightGBM")[k][2]]
wins = {}
for k in methods:
    best = min((conformal(m)[k][1], m) for m in MODELS if k in conformal(m) and conformal(m)[k][0] >= THR)
    wins[best[1]] = wins.get(best[1], 0) + 1
order = sorted(wins, key=wins.get)
fig, ax = plt.subplots(figsize=(7, 3.2))
ax.barh([nm(m) for m in order], [wins[m] for m in order], color=[BLUE] * len(order), height=0.6)
for i, m in enumerate(order):
    ax.text(wins[m] + 0.2, i, f"{wins[m]} of {len(methods)}", va="center", color=INK, fontsize=9)
ax.set_xlim(0, len(methods))
ax.set_xlabel("Number of conformal methods for which this regressor gives the narrowest valid interval")
ax.grid(axis="y", visible=False)
ax.set_title("3. Which regressor wins most often?", pad=22)
subtitle(ax, f"{len(methods)} ranked two-sided conformal methods; regressors with no win are not shown")
save(fig, "fig3_narrowest_regressor_count.png")

# ---- 4. coverage heatmap: regressor x approach ----
cols = ["Quantile\nregression", "CARD", "Conformal\n(median of 20)", "ACP"]
order = sorted(MODELS, key=median_valid_width)
grid = []
for m in order:
    conf = st.median(c for c, w, ok in conformal(m).values() if ok)
    grid.append([d["quantile_regression"][m]["coverage90"], d["card"][m]["coverage90_gauss"], conf,
                 d["acp"][m]["coverage"]])
cmap = LinearSegmentedColormap.from_list("div", ["#c0392b", "#f6b3ae", "#efefef", "#9dc8f7", "#1b64be"])
norm = TwoSlopeNorm(vmin=0.1, vcenter=0.9, vmax=1.0)
fig, ax = plt.subplots(figsize=(7.4, 5))
ax.imshow(grid, cmap=cmap, norm=norm, aspect="auto")
for i, row in enumerate(grid):
    for j, c in enumerate(row):
        bad = c < THR
        ax.text(j, i, f"{100 * c:.0f}%" + ("  ✗" if bad else ""), ha="center", va="center", fontsize=9.5,
                color="white" if (c < 0.45) else INK, fontweight="bold" if bad else "normal")
ax.set_xticks(range(len(cols)), cols)
ax.set_yticks(range(len(order)), [nm(m) for m in order])
ax.xaxis.tick_top()
ax.tick_params(length=0)
ax.grid(False)
for s in ax.spines.values():
    s.set_visible(False)
ax.set_xticks([x - 0.5 for x in range(1, len(cols))], minor=True)
ax.set_yticks([y - 0.5 for y in range(1, len(order))], minor=True)
ax.grid(which="minor", color="white", linewidth=2)
fig.subplots_adjust(top=0.80)
fig.text(0.0, 0.99, "4. Does each approach reach 90% coverage?", fontsize=12, fontweight="bold", color=INK, va="top")
fig.text(0.0, 0.94, f"Share of test points inside the 90% interval. ✗ = below the {100 * THR:.1f}% validity threshold;"
        "\nred = under-covers, blue = over-covers", color=INK2, fontsize=8.5, va="top")
save(fig, "fig4_coverage_heatmap.png")

# ---- 5. accuracy vs width ----
fig, ax = plt.subplots(figsize=(7, 4.4))
for m in MODELS:
    x, y = T[m]["test_rmse"], median_valid_width(m)
    ax.scatter(x, y, s=70, color=BLUE, edgecolor="white", linewidth=2, zorder=3)
    if m in ("TabNet", "GradientBoosting"):
        ax.annotate(nm(m), (x, y), xytext=(8, 0), textcoords="offset points", fontsize=8.5, color=INK, va="center")
hx, hy = T["HistGB"]["test_rmse"], median_valid_width("HistGB")
ax.annotate("HistGradientBoosting\n(best on both)", (hx, hy), xytext=(2.55, 15.2), fontsize=8.5,
            color=INK, ha="left", arrowprops=dict(arrowstyle="-", color=INK2, lw=0.8))
ax.annotate("XGBoost, LightGBM, CatBoost,\nPGBM, GPBoost, NGBoost", (3.15, 11.9), xytext=(3.7, 16.5), fontsize=8.5,
            color=INK, arrowprops=dict(arrowstyle="-", color=INK2, lw=0.8))
ax.set_xlabel("Test RMSE of the point prediction (MPa)")
ax.set_ylabel("Median conformal interval width (MPa)")
ax.set_xlim(2.5, 6.6)
ax.set_title("5. Better point predictions give narrower intervals", pad=22)
subtitle(ax, "One dot per regressor")
save(fig, "fig5_accuracy_vs_width.png")

# ---- 6. conclusion: coverage vs width for every regressor x approach ----
groups = {"Conformal prediction (20 methods)": ([], BLUE, "o"),
          "Quantile regression, distributions, CARD": ([], ORANGE, "s"),
          "Adaptive coverage policies (ACP)": ([], AQUA, "^")}
G = list(groups)
for m in MODELS:
    for c, w, ok in conformal(m).values():
        if ok:
            groups[G[0]][0].append((w, c))
    groups[G[1]][0].append((d["quantile_regression"][m]["width90"], d["quantile_regression"][m]["coverage90"]))
    groups[G[1]][0].append((d["card"][m]["width90_gauss"], d["card"][m]["coverage90_gauss"]))
    groups[G[2]][0].append((d["acp"][m]["interval_width"], d["acp"][m]["coverage"]))
for k, v in d["probabilistic"].items():
    groups[G[1]][0].append((v["width90_gauss"], v["coverage90_gauss"]))
XMAX = 40
fig, ax = plt.subplots(figsize=(8, 5))
ax.axhspan(THR, 1.02, color="#cce3fd", alpha=0.45, lw=0, zorder=0)
ax.axhline(0.9, color=INK2, lw=1, ls="--", zorder=1)
ax.text(XMAX - 0.5, 0.905, "target 90%", ha="right", va="bottom", fontsize=8.5, color=INK2)
ax.text(XMAX - 0.5, THR - 0.012, f"valid above {100 * THR:.1f}%", ha="right", va="top", fontsize=8.5, color=INK2)
for g, (pts, col, mk) in groups.items():
    xs = [min(w, XMAX) for w, c in pts]
    ys = [c for w, c in pts]
    ax.scatter(xs, ys, s=40, color=col, marker=mk, alpha=0.75, edgecolor="white", linewidth=1.2, label=g, zorder=3)
ax.annotate("valid and narrow", xy=(9.3, 0.915), xytext=(1.0, 0.975), fontsize=9, color=INK,
            arrowprops=dict(arrowstyle="->", color=INK2, lw=1))
ax.set_xlim(0, XMAX)
ax.set_ylim(0.1, 1.02)
ax.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0, decimals=0))
ax.set_xlabel(f"Width of the 90% interval (MPa); values above {XMAX} drawn at the edge")
ax.set_ylabel("Coverage on the test set")
ax.legend(loc="lower right", frameon=False, fontsize=8.5)
ax.set_title("6. Conformal prediction is consistently valid and narrow", pad=22)
subtitle(ax, "Every regressor × approach on Concrete. Best region: top left (high coverage, small width)")
save(fig, "fig6_coverage_vs_width_summary.png")
