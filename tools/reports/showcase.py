"""Showcase figures: one set per notebook, for any dataset (generalised from showcase_concrete.py).

Usage:  python showcase.py <repo> <dataset>
Writes docs/figures/<dataset>/*.png. Reads only stored outputs (no model is re-run).
"""
import json, os, sys
import numpy as np, pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

R = sys.argv[1] if len(sys.argv) > 1 else "../.."
DS = sys.argv[2] if len(sys.argv) > 2 else "concrete"
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import analysis as _A
E = _A.dsdir(R, DS)
OUT = f"{R}/docs/figures/{DS}"; os.makedirs(OUT, exist_ok=True)
UNIT = "MPa" if DS == "concrete" else "target units"
YNAME = "strength" if DS == "concrete" else "the target"

BLUE, ORANGE, AQUA, GREY, INK, INK2 = "#2a78d6", "#eb6834", "#1baf7a", "#c9c8c2", "#0b0b0b", "#52514e"
plt.rcParams.update({"font.size": 12, "axes.titlesize": 13, "legend.fontsize": 11, "axes.edgecolor": GREY, "axes.labelcolor": INK2, "xtick.color": INK2,
                     "ytick.color": INK2, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.grid": True, "grid.color": "#ecebe7", "grid.linewidth": 0.8, "axes.axisbelow": True,
                     "figure.facecolor": "white", "savefig.dpi": 160, "savefig.bbox": "tight"})
FEAT = {"C": "Cement (C)", "mp": "Mineral powder (mp)", "FA": "Fine aggregate (FA)", "CA": "Coarse aggregate (CA)",
        "F": "Fly ash (F)", "W_P": "Water/powder ratio (W_P)", "Adm": "Admixture (Adm)"}
SHORT = {"Random Forest": "RandomForest", "Gradient Boosting": "GradientBoosting", "HistGradientBoosting": "HistGB"}


def nf(x):
    """Readable number: thousands separators instead of scientific notation."""
    if x is None or not np.isfinite(x): return ""
    a = abs(x)
    return f"{x:,.0f}" if a >= 1000 else f"{x:.3g}"


def save(fig, name):
    fig.savefig(f"{OUT}/{name}.png"); plt.close(fig)


# ------------------------------------------------------------------ NB1: tuning
def nb1():
    d = json.load(open(f"{E}/hyperparameter_tuning/results/best_params.json"))
    rows = [dict(model=SHORT.get(k.split(" | ")[0], k.split(" | ")[0]), pruner=k.split(" | ")[1].replace("Pruner", ""),
                 cv=v["cv_rmse"], test=v["test_rmse"], r=v["test_corr_coef"]) for k, v in d.items()]
    df = pd.DataFrame(rows)
    best = df.loc[df.groupby("model").cv.idxmin()].set_index("model").sort_values("cv")
    sd = pd.read_csv(f"{E}/data/test.csv").iloc[:, -1].std()

    # Fig 1: CV RMSE (used to choose) and test RMSE (checked once), per model, as grouped bars
    order = best.sort_values("test").index
    fig, ax = plt.subplots(figsize=(13, 5.2))
    x = np.arange(len(order)); h = 0.38
    b1 = ax.bar(x - h / 2, best.loc[order, "cv"], h, color=BLUE, label="CV RMSE on the training data (used to choose the settings)")
    b2 = ax.bar(x + h / 2, best.loc[order, "test"], h, color=ORANGE, label="Test RMSE (measured once, after choosing)")
    ax.bar_label(b1, fmt=nf, fontsize=10, padding=2); ax.bar_label(b2, fmt=nf, fontsize=10, padding=2)
    ax.axhline(sd, color=INK2, ls="--", lw=1.2)
    ax.text(len(order) - 0.5, sd, f"std of the test target = {sd:.3g}", ha="right", va="bottom", fontsize=10, color=INK2)
    ax.set_xticks(x); ax.set_xticklabels(order, rotation=25, ha="right")
    ax.set_ylabel(f"RMSE ({UNIT}) — lower is better"); ax.set_ylim(0, 1.18 * max(best.cv.max(), best.test.max(), sd))
    ax.legend(loc="upper left", frameon=False, ncol=2)
    ax.grid(axis="x", visible=False)
    ax.set_title(f"Tuned regressors on {DS.replace('_', ' ')}, sorted by test RMSE", loc="left", color=INK)
    save(fig, "c1_rmse")

    # Fig 1b: pruning statistics: share of trials stopped early and total tuning time, per pruner
    ps = pd.read_excel(f"{E}/hyperparameter_tuning/results/test.xlsx", sheet_name="Pruning_Summary")
    ps["Pruner"] = ps.Pruner.str.replace("Pruner", "")
    g = ps.groupby("Pruner").agg(pruned=("Pruned_%", "mean")).sort_values("pruned")
    best_cv = ps.groupby("Model").Best_CV_RMSE.transform("min")
    g["wins"] = ps[ps.Best_CV_RMSE <= best_cv * (1 + 1e-9)].groupby("Pruner").size().reindex(g.index).fillna(0)
    fig, axs = plt.subplots(1, 2, figsize=(13, 4.6))
    bb = axs[0].barh(g.index, g.pruned, color=BLUE, height=0.6); axs[0].bar_label(bb, fmt="%.0f%%", padding=3, fontsize=10)
    axs[0].set_xlabel("trials stopped early (%), mean over the 10 models"); axs[0].set_xlim(0, 105)
    axs[0].set_title("How often each pruner stopped a trial", loc="left", color=INK)
    bb = axs[1].barh(g.index, g.wins, color=AQUA, height=0.6); axs[1].bar_label(bb, fmt="%.0f", padding=3, fontsize=10)
    axs[1].set_xlabel("models (of 10) for which this pruner reached the best CV RMSE (ties counted)"); axs[1].set_xlim(0, 11)
    axs[1].set_title("How often each pruner found the best setting", loc="left", color=INK)
    for ax in axs: ax.grid(axis="y", visible=False)
    fig.tight_layout(); save(fig, "c1_pruning")

    # Fig 2: does the pruner matter?  CV RMSE of each model x pruner, relative to the model's best
    piv = df.pivot(index="model", columns="pruner", values="cv").loc[best.index]
    rel = (piv.div(piv.min(axis=1), axis=0) - 1) * 100
    fig, ax = plt.subplots(figsize=(13, 5.2))
    im = ax.imshow(rel.values, cmap="Blues", vmin=0, vmax=8, aspect="auto")
    ax.set_xticks(range(rel.shape[1])); ax.set_xticklabels(rel.columns, rotation=30, ha="right")
    ax.set_yticks(range(rel.shape[0])); ax.set_yticklabels(rel.index); ax.grid(False)
    for i in range(rel.shape[0]):
        for j in range(rel.shape[1]):
            v = rel.values[i, j]
            ax.text(j, i, "best" if v < 0.05 else f"+{v:.0f}%" if v >= 1 else f"+{v:.1f}%", ha="center", va="center",
                    fontsize=10, color="white" if v > 6 else INK)
    cb = fig.colorbar(im, ax=ax, fraction=0.03); cb.set_label("CV RMSE above the model's best pruner (%, capped at 8)")
    ax.set_title("Effect of the pruner on the best CV RMSE (same model, same sampler)", loc="left", color=INK)
    save(fig, "c1_pruners")

    # Fig 3: predicted vs measured strength for the chosen model, with the median of the others
    t = pd.read_excel(f"{E}/hyperparameter_tuning/results/test_results.xlsx", sheet_name="data")
    yt = t.iloc[:, NF]; bm = best.test.idxmin(); col_ = [c for c in t.columns if str(c).startswith({"HistGB": "Hist", "GradientBoosting": "Gradient", "RandomForest": "Random"}.get(bm, bm)) and "Pred" in str(c)]
    pc = t[col_[0]]
    fig, ax = plt.subplots(figsize=(7, 7))
    e_ = float(best.loc[bm, "test"]); lo, hi = yt.min() - e_, yt.max() + e_
    ax.fill_between([lo, hi], [lo - e_, hi - e_], [lo + e_, hi + e_], color="#e6eef9", lw=0, label=f"± test RMSE band")
    ax.plot([lo, hi], [lo, hi], color=INK2, lw=1, ls="--")
    ax.scatter(yt, pc, s=28, color=BLUE, edgecolor="white", lw=0.6, label=f"{bm} (test RMSE {best.loc[bm,'test']:.2f})", zorder=3)
    ax.set_xlim(lo, hi); ax.set_ylim(lo, hi); ax.set_aspect("equal")
    ax.set_xlabel(f"Measured {YNAME} ({UNIT})"); ax.set_ylabel(f"Predicted ({UNIT})")
    ax.legend(loc="upper left", frameon=False, fontsize=9)
    ax.set_title(f"Lowest test RMSE: predictions on the {N} test points", loc="left", color=INK)
    save(fig, "c1_pred")

    # Fig 4: which inputs matter? share of importance, mean over the tree models (TabNet excluded: unscaled values)
    xl = pd.read_excel(f"{E}/hyperparameter_tuning/results/test_results.xlsx", sheet_name=None)
    sh, li = [], []
    for k, v in xl.items():
        if not k.endswith(" Scores") or k.startswith("TabNet"): continue
        i_ = int(np.where(v.iloc[:, 0].astype(str) == "Feature")[0][0])
        a = v.iloc[:i_].set_index("Feature")["LIME Importance"].astype(float)
        b = v.iloc[i_ + 1:].set_index(v.columns[0]).iloc[:, 0].astype(float)
        li.append(a / a.sum()); sh.append(b / b.sum())
    S = pd.concat(sh, axis=1).mean(axis=1); L = pd.concat(li, axis=1).mean(axis=1).reindex(S.index)
    order = S.sort_values().index[-12:]
    names = FEAT
    fig, ax = plt.subplots(figsize=(13, 0.42 * len(order) + 1.8))
    yy = np.arange(len(order)); h = 0.38
    ax.barh(yy + h / 2, S[order] * 100, h, color=BLUE, label="SHAP (average effect over all test points)")
    ax.barh(yy - h / 2, L[order] * 100, h, color=ORANGE, label="LIME (local linear fit around each point)")
    ax.set_yticks(yy); ax.set_yticklabels([names.get(f, f) for f in order])
    ax.set_xlabel("Share of total importance (%), mean over the tree models" + (" (top 12 features)" if NF > 12 else ""))
    ax.legend(loc="lower right", frameon=False, fontsize=9)
    ax.set_title("Feature importance: SHAP and LIME", loc="left", color=INK)
    save(fig, "c1_importance")

    if DS != "concrete": return best, rel, S, L
    # Fig 5: why not grid search? size of each search space vs the trials actually run
    grid = {"GradientBoosting": 3.19e8, "LightGBM": 4.42e6, "RandomForest": 2.56e6, "GPBoost": 1.47e6, "XGBoost": 5.18e5,
            "HistGB": 1.38e5, "CatBoost": 2.59e4, "TabNet": 1.38e4, "NGBoost": 384}
    fig, ax = plt.subplots(figsize=(13, 4.6))
    ks = list(grid)[::-1]
    ax.barh(ks, [grid[k] for k in ks], color=GREY, height=0.6, label="combinations a full grid search would have to try")
    ax.axvline(50, color=BLUE, lw=2); ax.text(55, len(ks) - 0.6, "50 trials per study\n(what the AutoSampler used)", color=BLUE, fontsize=9, va="top")
    ax.set_xscale("log"); ax.set_xlabel("Number of hyperparameter combinations (log scale)")
    ax.legend(loc="lower right", frameon=False, fontsize=9)
    ax.set_title("Search-space size relative to the trial budget", loc="left", color=INK)
    save(fig, "c1_search")
    return best, rel, S, L



# ------------------------------------------------------------------ shared helpers for steps 2-8
S_ = json.load(open(f"{os.path.dirname(os.path.abspath(__file__))}/summary/{DS}.json"))
MODELS = ["CatBoost", "GradientBoosting", "NGBoost", "PGBM", "XGBoost", "LightGBM", "GPBoost", "HistGB", "TabNet"]  # CV order
N = S_["data"]["n_test"]; THR = 0.9 - 1.645 * np.sqrt(0.09 / N)
SD = S_["data"]["target_stats"]["std"]
NF = len(S_["data"]["features"])
TS = S_["data"]["target_stats"]; YLO, YHI = TS["min"], TS["max"]; PAD = 0.08 * (YHI - YLO)
FILE = {"HistGB": "HGBM", "GradientBoosting": "Gradient Boosting"}
GREEN_BAND = "#e3f4ec"


def cov_axis(ax, label=True):
    ax.axvspan(THR * 100, 100.5, color=GREEN_BAND, lw=0, zorder=0)
    ax.axvline(90, color=INK2, lw=1, ls="--", zorder=1)
    ax.set_xlim(0, 101)


def dot_panels(rows, cols, titles, fname, colors=None, xlabels=None, suptitle=None, height=None, cov_cols=(0,), logx=(), pct_cols=()):
    """Horizontal bar panels. rows: list of labels; cols: list of arrays (one per panel)."""
    k = len(cols)
    ncol = 2 if k >= 3 else k
    nrow = int(np.ceil(k / ncol))
    fig, axs = plt.subplots(nrow, ncol, figsize=(13, nrow * (0.42 * len(rows) + 1.6)), squeeze=False)
    y = np.arange(len(rows))[::-1]
    for i, ax in enumerate(axs.flat):
        if i >= k:
            ax.set_visible(False); continue
        v = np.asarray(cols[i], float)
        if i in cov_cols:
            ax.axvspan(THR * 100, 100.5, color=GREEN_BAND, lw=0, zorder=0)
            ax.axvline(90, color=INK2, lw=1.2, ls="--", zorder=1); ax.set_xlim(0, 108)
        bars = ax.barh(y, v, height=0.62, color=colors if colors is not None else BLUE, zorder=2)
        if i in logx:
            ax.set_xscale("log")
        else:
            ax.set_xlim(0, 108 if i in cov_cols else 1.2 * np.nanmax(v))
        ax.bar_label(bars, labels=[f"{x:.0f}%" if (i in cov_cols or i in pct_cols) else nf(x) for x in v], padding=3, fontsize=10)
        ax.set_yticks(y); ax.set_yticklabels(rows)
        ax.set_title(titles[i], loc="left", color=INK)
        if xlabels and xlabels[i]: ax.set_xlabel(xlabels[i])
        ax.grid(axis="y", visible=False)
    if suptitle: fig.suptitle(suptitle, x=0.01, ha="left", color=INK)
    fig.tight_layout(); save(fig, fname)


def heat(ax, M, rows, cols, fmt, valid=None, cmap="Blues", vmin=None, vmax=None):
    im = ax.imshow(M, cmap=cmap, vmin=vmin, vmax=vmax, aspect="auto")
    ax.set_xticks(range(len(cols))); ax.set_xticklabels(cols, rotation=35, ha="right")
    ax.set_yticks(range(len(rows))); ax.set_yticklabels(rows); ax.grid(False)
    lo_ = vmin if vmin is not None else np.nanmin(M); hi_ = vmax if vmax is not None else np.nanmax(M)
    for i in range(M.shape[0]):
        for j in range(M.shape[1]):
            v = M[i, j]
            if np.isnan(v): continue
            bad = valid is not None and not valid[i, j]
            ax.text(j, i, fmt(v) + (" ✗" if bad else ""), ha="center", va="center", fontsize=9.5,
                    color="white" if (v - lo_) / (hi_ - lo_) > 0.6 else INK, fontweight="bold" if bad else "normal")
    return im


# ------------------------------------------------------------------ NB2: quantile regression
def nb2():
    Q = S_["quantile_regression"]
    rows = [m for m in MODELS if m in Q]
    cov = [Q[m]["coverage90"] * 100 for m in rows]; w = [Q[m]["width90"] for m in rows]
    cr = [Q[m]["crossing_rate"] * 100 for m in rows]; crps = [Q[m]["crps"] for m in rows]
    col = [AQUA if c >= THR * 100 else ORANGE for c in cov]
    dot_panels(rows, [cov, w, cr, crps], ["Coverage of the 90% interval (%)", f"Mean width ({UNIT})", "Points with crossed quantiles (%)",
               f"CRPS ({UNIT}, lower = better)"], "c2_qr", colors=col, pct_cols=(2,), xlabels=["dashed line = 90% target · green band = statistically consistent with 90%", "", "", ""])
    return pd.DataFrame(dict(coverage=cov, width=w, crossing=cr, crps=crps), index=rows)


# ------------------------------------------------------------------ NB3: predictive distributions
PROB = [("NGBoost", "native", "NGBoost_Prob"), ("PGBM", "native", "PGBM_Prob"), ("XGBoost", "IBUG", "XGB_Prob"),
        ("LightGBM", "IBUG", "LGBM_Prob"), ("CatBoost", "Treeffuser", "CatBoost_Prob_TF"), ("GradientBoosting", "Treeffuser", "GBoosting_Prob_TF"),
        ("XGBoost", "Treeffuser", "XGB_Prob_TF"), ("LightGBM", "Treeffuser", "LGBM_Prob_TF"), ("GPBoost", "Treeffuser", "GPBoost_Prob_TF")]
FAMC = {"native": ORANGE, "IBUG": BLUE, "Treeffuser": AQUA}


def nb3():
    from scipy.stats import norm
    P = S_["probabilistic"]; rows, cov, w, crps, rmse, col, pits = [], [], [], [], [], [], []
    for m, fam, f in PROB:
        key = m + (" (TF)" if fam == "Treeffuser" else "")
        v = P[key]; rows.append(f"{m} · {fam}"); col.append(FAMC[fam])
        cov.append(v["coverage90_gauss"] * 100); w.append(v["width90_gauss"]); crps.append(v.get("crps_gauss") or v.get("crps")); rmse.append(v["rmse"])
        d = pd.read_excel(f"{E}/probabilistic_distribution/results/{f}.xlsx", sheet_name="Predictions")
        pits.append(norm.cdf((d.Actual - d.Mean) / d.StdDev))
    dot_panels(rows, [cov, w, crps, rmse], ["Coverage of the 90% interval (%)", f"Mean width ({UNIT})", f"CRPS ({UNIT})", f"RMSE of the mean ({UNIT})"],
               "c3_prob", colors=col, xlabels=["bar colour: orange = native, blue = IBUG, green = Treeffuser", "log scale", "log scale", ""], logx=(1, 2))
    fig, axs = plt.subplots(3, 3, figsize=(13, 8.5), sharex=True)
    for ax, r, p, c in zip(axs.flat, rows, pits, col):
        ax.hist(p, bins=10, range=(0, 1), color=c, edgecolor="white", density=True)
        ax.axhline(1, color=INK2, ls="--", lw=1); ax.set_title(r, fontsize=9, loc="left", color=INK); ax.set_ylim(0, 4.5); ax.grid(axis="x", visible=False)
    for ax in axs[-1]: ax.set_xlabel("PIT value")
    fig.suptitle("PIT histograms (dashed line: uniform reference; U-shape: under-dispersed; hump: over-dispersed)", x=0.01, ha="left", fontsize=11, color=INK)
    fig.tight_layout(); save(fig, "c3_pit")
    return pd.DataFrame(dict(coverage=cov, width=w, crps=crps, rmse=rmse), index=rows)


# ------------------------------------------------------------------ NB4: CARD
def nb4():
    from scipy.stats import norm
    C = S_["card"]; Q = S_["quantile_regression"]; rows = [m for m in MODELS if m in C]
    cov = [C[m]["coverage90_gauss"] * 100 for m in rows]; w = [C[m]["width90_gauss"] for m in rows]
    crps = [C[m]["crps"] for m in rows]; ks = [C[m]["pit_ks"] for m in rows]
    dot_panels(rows, [cov, w, crps], ["Coverage of the 90% interval (%)", f"Mean width ({UNIT})", f"CRPS ({UNIT})"], "c4_card",
               colors=[AQUA if c >= THR * 100 else ORANGE for c in cov])
    # CRPS comparison: same model, quantile regression vs CARD
    fig, ax = plt.subplots(figsize=(13, 4.8)); x = np.arange(len(rows)); h = 0.38
    qc = [Q[m]["crps"] for m in rows]
    b1 = ax.bar(x - h / 2, qc, h, color=ORANGE, label="Quantile regression (notebook 2)")
    b2 = ax.bar(x + h / 2, crps, h, color=BLUE, label="CARD (notebook 4)")
    ax.bar_label(b1, fmt=nf, fontsize=10, padding=2); ax.bar_label(b2, fmt=nf, fontsize=10, padding=2)
    ax.set_xticks(x); ax.set_xticklabels(rows, rotation=25, ha="right"); ax.set_ylabel(f"CRPS ({UNIT}) — lower is better")
    ax.set_ylim(0, 1.2 * max(max(qc), max(crps))); ax.legend(frameon=False, loc="upper left", ncol=2); ax.grid(axis="x", visible=False)
    ax.set_title("CRPS by base model: quantile regression and CARD", loc="left", color=INK)
    save(fig, "c4_crps_vs_qr")
    d = pd.read_excel(f"{E}/probabilistic_distribution_card/results/CatBoost.xlsx", sheet_name="Predictions").sort_values("Actual").reset_index(drop=True)
    fig, ax = plt.subplots(figsize=(13, 4.6)); x = np.arange(len(d))
    lo, hi = d.Mean - 1.645 * d.StdDev, d.Mean + 1.645 * d.StdDev; inside = (d.Actual >= lo) & (d.Actual <= hi)
    ax.vlines(x, lo, hi, color=BLUE, lw=2.2, alpha=0.55, label="CARD 90% interval")
    ax.scatter(x[inside], d.Actual[inside], s=12, color=INK, zorder=3, label="measured, inside")
    ax.scatter(x[~inside], d.Actual[~inside], s=16, color=ORANGE, zorder=3, label="measured, outside")
    ax.set_xlabel("Test points, sorted by measured value"); ax.set_ylabel(UNIT); ax.legend(frameon=False, fontsize=8.5)
    ax.set_title(f"CARD intervals, CatBoost guide ({inside.mean()*100:.0f}% coverage)", loc="left", color=INK)
    save(fig, "c4_band")
    return pd.DataFrame(dict(coverage=cov, width=w, crps=crps, crps_qr=qc, pit_ks=ks), index=rows)


# ------------------------------------------------------------------ NB5 / NB6: conformal heatmaps
def conformal_heat(key, methods, labels, fname, title):
    D = S_[key]; rows = [m for m in MODELS if m in D]
    g_ = lambda m, k, f: (D[m].get(k) or {}).get(f)
    cov = np.array([[g_(m, k, "coverage") if g_(m, k, "coverage") is not None else np.nan for k in methods] for m in rows], float) * 100
    wid = np.array([[g_(m, k, "width") if g_(m, k, "width") is not None else np.nan for k in methods] for m in rows], float) / SD
    fig, axs = plt.subplots(2, 1, figsize=(13, 9.5))
    im = heat(axs[0], cov, rows, labels, lambda v: f"{v:.0f}", valid=cov >= THR * 100, cmap="Greens", vmin=70, vmax=100)
    fig.colorbar(im, ax=axs[0], fraction=0.025).set_label("coverage (%)")
    axs[0].set_title(f"Coverage (%) of the 90% interval · ✗ = below the {THR*100:.1f}% validity threshold", loc="left", color=INK)
    im = heat(axs[1], wid, rows, labels, lambda v: f"{v:.2f}", cmap="Blues", vmin=0.6, vmax=2.5)
    fig.colorbar(im, ax=axs[1], fraction=0.025).set_label("width / std(y)")
    axs[1].set_title(f"Width relative to the spread of {YNAME} (std = {SD:.3g} {UNIT}) · lower = sharper", loc="left", color=INK)
    fig.suptitle(title, x=0.01, ha="left", fontsize=11, color=INK); fig.tight_layout(); save(fig, fname)
    return pd.DataFrame(cov, index=rows, columns=labels), pd.DataFrame(wid, index=rows, columns=labels)


def band(ax, d, lo, hi, color, title):
    x = np.arange(len(d)); inside = (d.y >= d[lo]) & (d.y <= d[hi])
    ax.vlines(x, d[lo], d[hi], color=color, lw=2.2, alpha=0.55)
    ax.scatter(x[inside], d.y[inside], s=10, color=INK, zorder=3); ax.scatter(x[~inside], d.y[~inside], s=14, color=ORANGE, zorder=3)
    ax.set_title(f"{title}: coverage {inside.mean()*100:.0f}%, mean width {(d[hi]-d[lo]).mean():.3g} {UNIT}", loc="left", fontsize=9.5, color=INK)
    ax.set_ylim(YLO - PAD, YHI + PAD)


def nb5():
    c, w = conformal_heat("mapie_puncc", ["MAPIE SCP", "MAPIE CV+", "MAPIE J+aB", "PUNCC SplitCP", "PUNCC CVPlus", "PUNCC CQR"],
                          ["Split (MAPIE)", "CV+ (MAPIE)", "J+aB (MAPIE)", "Split (PUNCC)", "CV+ (PUNCC)", "CQR (PUNCC)"], "c5_heat",
                          "Notebook 5 · split, cross and bootstrap conformal on every model")
    m = pd.read_excel(f"{E}/conformal_predictions_mapie_puncc/results/CatBoost.xlsx", sheet_name="all_pred_values")
    pu = pd.read_excel(f"{E}/conformal_predictions_mapie_puncc/results/CatBoost.xlsx", sheet_name="conformal_predictions_PUNCC_values")
    d = pd.DataFrame({"y": m[m.strategy == "SCP"].y_true.values})
    for st in ["SCP", "J+aB"]:
        q = m[m.strategy == st]; d[st + "_lo"] = q.ymin.values; d[st + "_hi"] = q.ymax.values
    d["CQR_lo"] = pu.CQR_lower.values; d["CQR_hi"] = pu.CQR_upper.values
    d = d.sort_values("y").reset_index(drop=True)
    fig, axs = plt.subplots(3, 1, figsize=(13, 9), sharex=True)
    for ax, (k, t, c_) in zip(axs, [("SCP", "Split conformal (MAPIE)", BLUE), ("J+aB", "Jackknife+-after-bootstrap (MAPIE)", AQUA), ("CQR", "CQR (PUNCC)", ORANGE)]):
        band(ax, d, k + "_lo", k + "_hi", c_, t); ax.set_ylabel(UNIT)
    axs[-1].set_xlabel("Test points sorted by measured value (orange: outside the interval)")
    fig.suptitle("CatBoost: split, J+aB and CQR intervals on the test set", x=0.01, ha="left", fontsize=11, color=INK)
    fig.tight_layout(); save(fig, "c5_band")
    return c, w


NB6M = ["NexCP Split", "NexCP Full", "NexCP CV+", "NexCP Jackknife+ aB", "Online Split", "Online CV+", "Online Jackknife+ aB",
        "ACI", "FACI", "SF-OGD", "SAOCP", "MFCS Split", "MFCS Full", "COP", "AlphaNet Conformal"]
NB6L = ["NexCP Split", "NexCP Full†", "NexCP CV+", "NexCP J+aB", "Online Split", "Online CV+", "Online J+aB",
        "ACI", "FACI", "SF-OGD", "SAOCP", "MFCS Split", "MFCS Full", "COP", "AlphaNet"]


def nb6():
    c, w = conformal_heat("nexcp_online", NB6M, NB6L, "c6_heat", "Notebook 6 · weighted (NexCP), online, MFCS and COP conformal on every model")
    v = pd.read_excel(f"{E}/conformal_predictions_nexcp_adaptivecp_mfcs/results/CatBoost.xlsx", sheet_name="ONLINECP_Values")
    fig, axs = plt.subplots(1, 2, figsize=(13, 4.8)); t = np.arange(1, len(v) + 1)
    for k, col, lab in [("Online-Split", GREY, "Online split (fixed cut-off)"), ("ACI", ORANGE, "ACI"), ("FACI", BLUE, "FACI"), ("MFCS-Full", AQUA, "MFCS Full")]:
        y, lo, hi = v[k + "_true"], v[k + "_lower"], v[k + "_upper"]
        hit = ((y >= lo) & (y <= hi)).astype(float)
        axs[0].plot(t, np.cumsum(hit) / t * 100, color=col, lw=2, label=lab)
        axs[1].plot(t, hi - lo, color=col, lw=2 if k != "Online-Split" else 2.5, label=lab)
    axs[0].axhline(90, color=INK2, ls="--", lw=1); axs[0].set_ylim(60, 101); axs[0].set_xlabel("test points revealed so far"); axs[0].set_ylabel("running coverage (%)")
    axs[1].set_xlabel("test point (in stored order)"); axs[1].set_ylabel(f"interval width ({UNIT}, log scale)"); axs[1].set_yscale("log")
    axs[0].set_title("Running coverage", loc="left", color=INK)
    axs[1].set_title("Interval width per test point", loc="left", color=INK)
    axs[1].legend(frameon=False, fontsize=8.5, ncol=4, loc="upper center", bbox_to_anchor=(-0.1, -0.2))
    fig.suptitle("CatBoost: online conformal methods with sequentially revealed labels", x=0.01, ha="left", fontsize=11, color=INK)
    fig.tight_layout(); save(fig, "c6_online")
    ex = {m: S_["nexcp_online"][m].get("EXTREME CP") for m in MODELS if m in S_["nexcp_online"]}
    return c, w, ex


# ------------------------------------------------------------------ NB7: ACP
def nb7():
    A = S_["acp"]; rows = [m for m in MODELS if m in A]
    fig, axs = plt.subplots(1, 2, figsize=(13, 5.2), sharey=True); y = np.arange(len(rows))[::-1]
    tg = [A[m]["Target_coverage"] * 100 for m in rows]; cv = [A[m]["coverage"] * 100 for m in rows]
    h = 0.38
    b1 = axs[0].barh(y + h / 2, tg, h, color=ORANGE, label="learned target 1 − α̃")
    b2 = axs[0].barh(y - h / 2, cv, h, color=BLUE, label="realised coverage")
    axs[0].bar_label(b1, fmt="%.0f%%", padding=2, fontsize=9.5); axs[0].bar_label(b2, fmt="%.0f%%", padding=2, fontsize=9.5)
    axs[0].axvline(90, color=INK2, ls="--", lw=1); axs[0].set_xlim(0, 112)
    axs[0].legend(frameon=False, loc="upper center", bbox_to_anchor=(0.5, -0.12), ncol=2)
    axs[0].set_title("Learned target and realised coverage (%)", loc="left", color=INK); axs[0].grid(axis="y", visible=False)
    jab = [S_["mapie_puncc"][m]["MAPIE J+aB"]["width"] for m in rows]; aw = [A[m]["interval_width"] for m in rows]
    h = 0.38
    b1 = axs[1].barh(y + h / 2, aw, h, color=BLUE, label="ACP"); b2 = axs[1].barh(y - h / 2, jab, h, color=GREY, label="J+aB (notebook 5, 90%)")
    axs[1].bar_label(b1, fmt=nf, padding=2, fontsize=9.5); axs[1].bar_label(b2, fmt=nf, padding=2, fontsize=9.5); axs[1].grid(axis="y", visible=False)
    axs[1].set_xlabel(f"mean width ({UNIT})"); axs[1].legend(frameon=False, fontsize=8.5, loc="upper center", bbox_to_anchor=(0.5, -0.15), ncol=2)
    axs[1].set_title("Mean width: ACP and J+aB", loc="left", color=INK)
    axs[0].set_yticks(y); axs[0].set_yticklabels(rows)
    fig.tight_layout(); save(fig, "c7_acp")
    L = pd.read_excel(f"{E}/conformal_predictions_adaptive_coverage_policies/results/CatBoost.xlsx", sheet_name="acp_lambda_comparison")
    fig, ax = plt.subplots(figsize=(13, 4.6))
    ax.plot(L.Target_coverage * 100, L.test_coverage * 100, "-o", color=BLUE, ms=8)
    for _, r in L.iterrows(): ax.annotate(f"λ = {r['lambda']:.0f}\nwidth {r.width:.3g}", (r.Target_coverage * 100, r.test_coverage * 100), textcoords="offset points", xytext=(8, -18), fontsize=8.5, color=INK2)
    ax.margins(0.25)
    ax.set_xlabel("learned target coverage (%)"); ax.set_ylabel("realised test coverage (%)")
    ax.set_title("CatBoost: effect of λ on coverage and width", loc="left", color=INK)
    save(fig, "c7_lambda")
    return pd.DataFrame(dict(target=tg, coverage=cv, width=aw, jab_width=jab), index=rows)


# ------------------------------------------------------------------ NB8: HCM
def nb8():
    H = S_["hcm"]; d = pd.read_excel(f"{E}/hyperspherical_confidence_mapping_hcm/results/HCM.xlsx", sheet_name="Predictions")
    pa = pd.read_excel(f"{E}/hyperspherical_confidence_mapping_hcm/results/HCM.xlsx", sheet_name="Predicted_vs_Actual")
    fig, axs = plt.subplots(1, 3, figsize=(13, 4.6))
    lv = ["±1σ̂", "±2σ̂", "±3σ̂"]; nom = [68.3, 95.4, 99.7]; got = [H["Cov@1Sigma"] * 100, H["Cov@2Sigma"] * 100, H["Cov@3Sigma"] * 100]
    x = np.arange(3); axs[0].bar(x - 0.2, nom, 0.4, color=GREY, label="nominal"); axs[0].bar(x + 0.2, got, 0.4, color=BLUE, label="HCM")
    axs[0].set_xticks(x); axs[0].set_xticklabels(lv); axs[0].set_ylim(0, 105); axs[0].legend(frameon=False, fontsize=8.5); axs[0].set_ylabel("coverage (%)")
    axs[0].set_title("Coverage at ±1, 2, 3 σ̂ (%)", loc="left", color=INK)
    for c_ in axs[0].containers: axs[0].bar_label(c_, fmt="%.0f", padding=2, fontsize=9.5)
    lo, hi = YLO - PAD, YHI + PAD
    axs[1].plot([lo, hi], [lo, hi], ls="--", color=INK2, lw=1); axs[1].scatter(pa.Actual, pa.Mean, s=16, color=BLUE)
    axs[1].set_xlim(lo, hi); axs[1].set_ylim(lo, hi); axs[1].set_xlabel(f"measured ({UNIT})"); axs[1].set_ylabel(f"HCM prediction ({UNIT})")
    axs[1].set_title(f"HCM predictions (RMSE {nf(H['RMSE'])})", loc="left", color=INK)
    axs[2].scatter(d.Sigma_Hat, d.Absolute_Error, s=16, color=ORANGE); axs[2].set_xlabel(f"predicted uncertainty σ̂ ({UNIT})"); axs[2].set_ylabel(f"actual |error| ({UNIT})")
    axs[2].set_title(f"σ̂ and |error| (Spearman {H['Spearman']:+.2f})", loc="left", color=INK)
    fig.suptitle("Notebook 8 · hyperspherical confidence mapping (one network, no base model)", x=0.01, ha="left", fontsize=11, color=INK)
    fig.tight_layout(); save(fig, "c8_hcm")
    return H


# ------------------------------------------------------------------ overall: every interval in one picture
def overall():
    pts = []
    for m, v in S_["quantile_regression"].items(): pts.append(("Quantile regression", m, v["coverage90"], v["width90"]))
    for k, v in S_["probabilistic"].items(): pts.append(("Predictive distribution", k, v["coverage90_gauss"], v["width90_gauss"]))
    for m, v in S_["card"].items(): pts.append(("CARD", m, v["coverage90_gauss"], v["width90_gauss"]))
    for m, d in S_["mapie_puncc"].items():
        for k, v in d.items(): pts.append(("Conformal (steps 5–6)", m, v["coverage"], v["width"]))
    for m, d in S_["nexcp_online"].items():
        for k, v in d.items():
            if k in ("EXTREME CP", "AlphaNet Conformal") or v.get("note"): continue
            pts.append(("Conformal (steps 5–6)", m, v["coverage"], v["width"]))
    D = pd.DataFrame(pts, columns=["family", "model", "cov", "w"]); D["cov"] *= 100; D["rw"] = D.w / SD
    fig, ax = plt.subplots(figsize=(13, 6.2))
    ax.axvspan(THR * 100, 101, color=GREEN_BAND, lw=0); ax.axvline(90, color=INK2, ls="--", lw=1)
    for fam, col, mk in [("Conformal (steps 5–6)", BLUE, "o"), ("Quantile regression", ORANGE, "s"), ("Predictive distribution", "#6250d6", "D"), ("CARD", "#eda100", "^")]:
        q = D[D.family == fam]; ax.scatter(q["cov"], q.rw, s=26 if fam.startswith("Conf") else 42, color=col, marker=mk, alpha=0.75 if fam.startswith("Conf") else 0.95,
                                           edgecolor="white", lw=0.5, label=f"{fam} ({len(q)})")
    ax.set_yscale("log"); ax.set_yticks([0.1, 0.2, 0.5, 1, 2, 4, 8, 16, 32]); ax.set_yticklabels(["0.1", "0.2", "0.5", "1", "2", "4", "8", "16", "32"])
    ax.set_xlim(10, 101); ax.set_xlabel("coverage of the 90% interval (%) — green band = statistically OK")
    ax.set_ylabel(f"width / std({YNAME}), log scale — lower = sharper")
    ax.legend(frameon=False, fontsize=9, loc="upper left")
    ax.set_title(f"Coverage and relative width of every 90% interval on {DS.replace('_', ' ')}", loc="left", color=INK)
    save(fig, "c9_overall")
    return D


if __name__ == "__main__":
    import traceback
    MODELS[:] = [m for m in MODELS if m in S_["mapie_puncc"]]
    for f in (nb1, nb2, nb3, nb4, nb5, nb6, nb7, nb8, overall):
        try: f()
        except Exception as e: print(f"{DS}: {f.__name__} FAILED: {type(e).__name__}: {e}")
    print(DS, "figures:", len([p for p in os.listdir(OUT) if p.startswith("c")]))
