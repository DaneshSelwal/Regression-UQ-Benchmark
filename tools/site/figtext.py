"""Figures of every notebook (made by tools/reports/showcase.py) and the text that explains them.

FIGS: notebook -> [(file stem, caption, how to read it)].
findings(S, nb, unit): sentences computed from tools/reports/summary/<dataset>.json, so that each page
says what its own figures show.
"""
from __future__ import annotations

import math
import statistics as st

FIGS = {
    1: [("c1_rmse", "Cross-validated and test RMSE of every tuned model",
         "Filled dots are the CV RMSE on the training data, the number used to choose the settings. Open dots are the "
         "test RMSE, measured once after the choice. Short grey lines mean the CV estimate was honest. The ★ marks the "
         "model with the lowest CV RMSE."),
        ("c1_pruners", "Effect of the Optuna pruner on the best CV RMSE",
         "Each row is a model, each column a pruner. A cell shows how much worse that pruner's best setting was than the "
         "model's best pruner. Pale rows mean the pruner hardly matters for that model."),
        ("c1_pred", "Predictions of the model with the lowest test RMSE",
         "Each dot is a test point. Points on the dashed diagonal are predicted exactly; the shaded band is ± one test "
         "RMSE. Points far outside the band are where any interval will have to be wide."),
        ("c1_importance", "Which inputs the tuned models rely on (SHAP and LIME)",
         "Bars are each feature's share of the total importance, averaged over the tree models. SHAP measures the average "
         "effect over all test points; LIME fits a local linear model around each point. Where the two agree, the "
         "ranking is robust."),
        ("c1_search", "Search-space size against the trial budget",
         "Grey bars are the number of combinations a full grid search would need; the blue line is the 50 trials the "
         "AutoSampler used per study.")],
    2: [("c2_qr", "Quantile regression: coverage, width, crossing and CRPS per model",
         "Left panel: the dashed line is the 90% target and the green band is the range that is statistically "
         "consistent with 90% on this test set. Green dots are valid, orange dots are not. The crossing panel shows "
         "the share of test points whose 13 quantile predictions were out of order before sorting.")],
    3: [("c3_prob", "Predictive distributions: coverage, width, CRPS and RMSE",
         "Colours give the family: orange = native NGBoost/PGBM Gaussian, blue = IBUG, aqua = Treeffuser. Width and CRPS "
         "are on log scales because Treeffuser can be orders of magnitude wider."),
        ("c3_pit", "PIT histograms of every distribution",
         "If a distribution is right, its PIT values are uniform and the bars follow the dashed line at 1. A U shape "
         "(tall outer bars) means the distribution is too narrow (over-confident); a hump in the middle means it is too "
         "wide.")],
    4: [("c4_card", "CARD guided by each tuned model: coverage, width, CRPS",
         "Same layout as the quantile-regression figure. Orange dots fall below the validity threshold."),
        ("c4_crps_vs_qr", "CRPS of CARD against quantile regression, per base model",
         "Each line joins the same base model under the two approaches. Blue to the left of orange means CARD's "
         "distribution scores better."),
        ("c4_band", "CARD intervals on the test set (CatBoost guide)",
         "Each vertical bar is one test point's 90% interval, sorted by the measured value. Black dots are covered, "
         "orange dots are missed. Narrow bars with many orange dots are the signature of an over-confident "
         "distribution.")],
    5: [("c5_heat", "Coverage and relative width of six conformal methods on every model",
         "Top: coverage in percent; ✗ marks cells below the validity threshold. Bottom: width divided by the standard "
         "deviation of the test target, so 1.0 means an interval as wide as one standard deviation. Read the top panel "
         "first (is it valid?), then the bottom one (how sharp?)."),
        ("c5_band", "Split, J+aB and CQR intervals of CatBoost on the test set",
         "Each bar is a test point's interval. Split conformal gives the same width everywhere; CQR's width follows the "
         "quantile models, so it can widen where the data are noisy.")],
    6: [("c6_heat", "Coverage and relative width of the weighted, online, MFCS and COP methods",
         "Same reading as the notebook-5 heatmap. † (NexCP Full) marks widths that are lower bounds, because some "
         "intervals reached the edge of the label grid."),
        ("c6_online", "Online conformal methods on CatBoost, in test order",
         "Left: running coverage as labels are revealed one by one; a method that adapts well settles near the dashed "
         "90% line. Right: the width each method chose for each point (log scale). Spikes are the method reacting to a "
         "run of misses.")],
    7: [("c7_acp", "ACP: learned target, realised coverage and width",
         "Left: orange is the coverage the policy asked for (1 − α̃), blue the coverage it obtained. Compare the two "
         "with each other, not with 90%. Right: ACP width against the 90% J+aB interval of notebook 5."),
        ("c7_lambda", "Effect of λ on coverage and width (CatBoost)",
         "Each dot is one λ. A larger λ makes a miss more expensive, so the learned target and the width both rise.")],
    8: [("c8_hcm", "HCM: coverage at 1, 2, 3 σ̂, point accuracy, and σ̂ against the actual error",
         "Left: grey bars are the Gaussian ideal, blue bars what HCM achieved. Middle: HCM's own point predictions. "
         "Right: if σ̂ were informative, larger σ̂ would go with larger errors (a rising cloud).")],
}
NAME = {"HistGB": "HistGradientBoosting"}


def thr(n):
    return 0.9 - 1.645 * math.sqrt(0.09 / n)


def p(x):
    return f"{100 * x:.1f}%"


def g(x):
    return f"{x:,.0f}" if abs(x) >= 1000 else f"{x:.3g}"


def findings(S: dict, nb: int, unit: str) -> list[str]:
    n = S["data"]["n_test"]; T = thr(n); u = f" {unit}" if unit else ""
    F: list[str] = []
    nm = lambda m: NAME.get(m, m)
    if nb == 1:
        t = {m: v for m, v in S["tuning"].items() if v["test_rmse"] is not None}
        bt = min(t, key=lambda m: t[m]["test_rmse"]); bc = min(t, key=lambda m: t[m]["cv_rmse"])
        F.append(f"The lowest test RMSE is **{nm(bt)}** ({g(t[bt]['test_rmse'])}{u}); the lowest CV RMSE is "
                 f"{nm(bc)} ({g(t[bc]['cv_rmse'])}{u})." + (" The same model wins both." if bt == bc else
                 " The two rankings differ, which is common when the test set is small."))
        trees = [v["test_rmse"] for m, v in t.items() if m not in ("TabNet",)]
        F.append(f"The tree models' test RMSEs span {g(min(trees))}–{g(max(trees))}{u}, against a target standard "
                 f"deviation of {g(S['data']['target_stats']['std'])}{u}.")
        if "TabNet" in t:
            F.append(f"TabNet's test RMSE is {g(t['TabNet']['test_rmse'])}{u} "
                     f"({t['TabNet']['test_rmse'] / t[bt]['test_rmse']:.1f}× the best model).")
        lower = sum(1 for v in t.values() if v["test_rmse"] < v["cv_rmse"])
        F.append(f"For {lower} of {len(t)} models the test RMSE is below the CV RMSE, so the cross-validation did not "
                 f"flatter the models.")
    elif nb == 2:
        Q = S["quantile_regression"]; ok = [m for m in Q if Q[m]["coverage90"] >= T]
        F.append(f"**{len(ok)} of {len(Q)}** models reach the validity threshold of {p(T)}"
                 + (f": {', '.join(nm(m) for m in ok)}." if ok else "."))
        c = [Q[m]["coverage90"] for m in Q]
        F.append(f"Coverage ranges from {p(min(c))} to {p(max(c))}; the median is {p(st.median(c))}.")
        cr = [Q[m]["crossing_rate"] for m in Q]
        F.append(f"Quantiles cross on {100 * min(cr):.0f}–{100 * max(cr):.0f}% of test points, depending on the model.")
        if ok:
            b = min(ok, key=lambda m: Q[m]["width90"])
            F.append(f"The narrowest valid interval is {nm(b)}'s ({g(Q[b]['width90'])}{u} at {p(Q[b]['coverage90'])}).")
    elif nb in (3, 4):
        D = S["probabilistic" if nb == 3 else "card"]
        lab = (lambda k: (f"Treeffuser on {nm(k[:-5])}" if k.endswith(" (TF)") else f"IBUG on {k}" if k in ("XGBoost", "LightGBM")
                          else f"{k} (native)")) if nb == 3 else nm
        ok = [k for k in D if D[k]["coverage90_gauss"] >= T]
        F.append(f"**{len(ok)} of {len(D)}** {'distributions' if nb == 3 else 'guide models'} reach {p(T)} coverage.")
        b = min(D, key=lambda k: D[k].get("crps_gauss") or 9e9)
        F.append(f"The lowest CRPS is {lab(b)} ({g(D[b]['crps_gauss'])}{u}, coverage {p(D[b]['coverage90_gauss'])}).")
        diag = [(D[k].get("diagnosis") or "").split(" (")[0] for k in D]
        cnt = {d: diag.count(d) for d in set(diag) if d}
        if cnt:
            F.append("PIT diagnosis: " + ", ".join(f"{v} × {k.lower()}" for k, v in sorted(cnt.items(), key=lambda kv: -kv[1])) + ".")
        if nb == 4:
            Q = S["quantile_regression"]; both = [m for m in D if m in Q and D[m].get("crps") and Q[m].get("crps")]
            better = sum(1 for m in both if D[m]["crps"] < Q[m]["crps"])
            F.append(f"CARD has a lower CRPS than quantile regression for {better} of {len(both)} base models.")
        if ok:
            w = min(ok, key=lambda k: D[k]["width90_gauss"])
            F.append(f"The narrowest valid interval is {lab(w)} ({g(D[w]['width90_gauss'])}{u}).")
    elif nb in (5, 6):
        D = S["mapie_puncc" if nb == 5 else "nexcp_online"]
        cells = [(m, k, v) for m, d in D.items() for k, v in d.items() if v and v.get("coverage") is not None
                 and k != "EXTREME CP"]
        ok = [c for c in cells if c[2]["coverage"] >= T]
        F.append(f"**{len(ok)} of {len(cells)}** model × method intervals are valid (coverage ≥ {p(T)}).")
        rank = [c for c in ok if "edge" not in (c[2].get("note") or "")]
        if rank:
            b = min(rank, key=lambda c: c[2]["width"])
            F.append(f"The sharpest valid interval is **{b[1]} on {nm(b[0])}**: width {g(b[2]['width'])}{u} at "
                     f"{p(b[2]['coverage'])} coverage.")
            by = {}
            for m, k, v in rank:
                by.setdefault(m, []).append(v["width"])
            med = sorted(((st.median(w), m) for m, w in by.items()))
            F.append(f"By median valid width, the sharpest base model is {nm(med[0][1])} ({g(med[0][0])}{u}) and the widest "
                     f"{nm(med[-1][1])} ({g(med[-1][0])}{u}).")
        bad = sorted({k for m, k, v in cells if v["coverage"] < T})
        if bad:
            F.append("Methods with at least one invalid interval: " + ", ".join(bad) + ".")
        nr = sum(1 for d in D.values() for v in d.values() if v and "not run" in (v.get("note") or ""))
        if nr:
            F.append(f"{nr} model × method combinations were not run (out of compute).")
    elif nb == 7:
        A = S["acp"]; lv = {m: v["Target_coverage"] for m, v in A.items() if v.get("Target_coverage") is not None}
        sat = [m for m, t in lv.items() if t < 0.01]
        F.append(f"The learned target ranges from {p(min(lv.values()))} to {p(max(lv.values()))}; realised coverage from "
                 f"{p(min(v['coverage'] for v in A.values()))} to {p(max(v['coverage'] for v in A.values()))}.")
        if sat:
            F.append(f"**Saturated** (α̃ pushed to its limit, so the learned level means nothing): {', '.join(nm(m) for m in sat)}.")
        J = S["mapie_puncc"]; r = [A[m]["interval_width"] / J[m]["MAPIE J+aB"]["width"] for m in A if m in J and "MAPIE J+aB" in J[m]]
        if r:
            F.append(f"ACP intervals are a median {st.median(r):.1f}× as wide as the 90% J+aB intervals of the same model.")
    elif nb == 8:
        H = S["hcm"]
        F.append(f"Coverage at ±1/2/3 σ̂ is {p(H['Cov@1Sigma'])} / {p(H['Cov@2Sigma'])} / {p(H['Cov@3Sigma'])} "
                 f"(ideal 68.3% / 95.4% / 99.7%); the 95% interval covers {p(H['Coverage_95Interval'])} "
                 + ("which is **valid**." if H["Coverage_95Interval"] >= 0.95 - 1.645 * math.sqrt(0.95 * 0.05 / n) else "which is **not valid**."))
        best = min(v["test_rmse"] for v in S["tuning"].values() if v["test_rmse"] is not None)
        F.append(f"HCM's RMSE is {g(H['RMSE'])}{u}, against {g(best)}{u} for the best tuned model.")
        F.append(f"The Spearman correlation between σ̂ and the absolute error is {H['Spearman']:+.2f}: "
                 + ("σ̂ is informative but weak." if 0 < H["Spearman"] < 0.4 else "σ̂ tracks the error reasonably." if H["Spearman"] >= 0.4 else "σ̂ does not track the error."))
    return F


def section(S: dict, nb: int, unit: str, figdir: str, title: str, exists) -> str:
    out = []
    figs = [f for f in FIGS[nb] if exists(f[0])]
    if figs:
        out.append(f"### Figures\n")
        for stem, cap, how in figs:
            out.append(f'<figure markdown="span">\n  ![{cap}]({figdir}/{stem}.png)\n  <figcaption>{cap}.</figcaption>\n</figure>\n')
            out.append(f"**How to read it.** {how}\n")
    F = findings(S, nb, unit)
    if F:
        out.append(f"### What the results show on {title}\n")
        out.append("\n".join(f"* {s}" for s in F) + "\n")
    return "\n".join(out)
