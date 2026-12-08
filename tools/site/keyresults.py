"""'Key results' bullets of a dataset page, computed from tools/reports/summary/<dataset>.json.

The conformal comparison follows the evaluation protocol of the website: the 20 two-sided conformal methods of
notebooks 5 and 6 (NexCP full and the one-sided Extreme CP excluded), validity judged with the one-sided binomial
threshold 0.9 - 1.645 * sqrt(0.09 / n_test), and a regressor's sharpness taken as the median width of its valid
intervals.
"""
from __future__ import annotations

import math
import statistics

NB5 = ["MAPIE SCP", "MAPIE CV+", "MAPIE J+aB", "PUNCC SplitCP", "PUNCC CVPlus", "PUNCC CQR"]
NB6 = ["NexCP Split", "NexCP Jackknife+ aB", "NexCP CV+", "Online Split", "Online CV+", "Online Jackknife+ aB",
       "ACI", "FACI", "SF-OGD", "SAOCP", "MFCS Split", "MFCS Full", "COP", "AlphaNet Conformal"]
NAME = {"HistGB": "HistGradientBoosting"}


def threshold(n: int) -> float:
    return 0.9 - 1.645 * math.sqrt(0.09 / n)


def conformal_cells(S: dict) -> dict[str, list[tuple[float, float]]]:
    """regressor -> [(coverage, width)] over the 20 ranked conformal methods that were run."""
    cells: dict[str, list[tuple[float, float]]] = {}
    for m, row in S["mapie_puncc"].items():
        cells.setdefault(m, []).extend((row[k]["coverage"], row[k]["width"]) for k in NB5
                                       if k in row and row[k].get("coverage") is not None)
    for m, row in S["nexcp_online"].items():
        cells.setdefault(m, []).extend((row[k]["coverage"], row[k]["width"]) for k in NB6
                                       if row.get(k) and row[k].get("coverage") is not None)
    return cells


def fmt(x: float, unit: str) -> str:
    s = f"{x:.1f}" if abs(x) >= 100 else f"{x:.2f}" if abs(x) >= 1 else f"{x:.3f}"
    return f"{s} {unit}".rstrip()


def bullets(S: dict, unit: str = "") -> list[str]:
    n = S["data"]["n_test"]
    t = threshold(n)
    out = []

    tun = {m: v["test_rmse"] for m, v in S["tuning"].items() if v.get("test_rmse") is not None and m != "RandomForest"}
    best = min(tun, key=tun.get)
    out.append(f"**Point accuracy:** {NAME.get(best, best)} has the lowest test RMSE ({fmt(tun[best], unit)}); "
               f"the {len(tun)} regressors carried into the UQ notebooks span {fmt(min(tun.values()), unit)}–"
               f"{fmt(max(tun.values()), unit)}.")

    cells = conformal_cells(S)
    total = sum(len(c) for c in cells.values())
    valid = sum(1 for c in cells.values() for cov, _ in c if cov >= t)
    med = {m: statistics.median(w for cov, w in c if cov >= t) for m, c in cells.items() if any(cov >= t for cov, _ in c)}
    sharp = min(med, key=med.get)
    out.append(f"**Conformal prediction:** {valid} of {total} method–regressor combinations are valid (coverage at least "
               f"{100 * t:.1f}%, the 90% threshold for {n} test points); {NAME.get(sharp, sharp)} gives the narrowest "
               f"valid intervals (median width {fmt(med[sharp], unit)}).")

    qr = sum(1 for v in S["quantile_regression"].values() if v.get("coverage90") is not None and v["coverage90"] >= t)
    card = sum(1 for v in S["card"].values() if v.get("coverage90_gauss") is not None and v["coverage90_gauss"] >= t)
    out.append(f"**Model-based intervals:** quantile regression is valid for {qr} of {len(S['quantile_regression'])} "
               f"regressors and CARD for {card} of {len(S['card'])}.")
    return out
