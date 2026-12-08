"""Extract the results that the website shows beyond tools/reports/summary/<dataset>.json.

Writes tools/reports/summary/<dataset>_extra.json with
* tuning: the Optuna pruning summary (trials, completed, pruned, best CV RMSE, test RMSE, time) of every
  model × pruner, and the hyperparameters of each model's selected setting (lowest CV RMSE);
* acp_lambda: coverage and width of every regressor's ACP run at each λ.
Reads only the stored notebook outputs (no model is re-run). Needs pandas and openpyxl.

Usage: python tools/site/extras.py            (all datasets with a summary)
"""
from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
SUMMARY = ROOT / "tools" / "reports" / "summary"
SHORT = {"Random Forest": "RandomForest", "Gradient Boosting": "GradientBoosting", "HistGradientBoosting": "HistGB"}
ACP_FILE = {"HistGB": "HGBM", "GradientBoosting": "Gradient Boosting"}
SKIP_PARAMS = {"n_jobs", "random_state", "verbose", "warm_start", "verbosity", "silent", "seed", "thread_count",
               "logging_level", "allow_writing_files", "num_threads", "device_name", "n_d_n_a_tie", "random_seed"}


def folder(ds: str) -> Path:
    main = ROOT / "notebooks" / f"{ds}_uncertainty_analysis"
    return main if main.exists() else ROOT / "examples" / f"{ds}_uncertainty_analysis"


def clean(v):
    if isinstance(v, str) and v.startswith("<class '"):
        return v[8:-2].rsplit(".", 1)[-1]          # "<class 'a.b.Normal'>" -> "Normal"
    if isinstance(v, float):
        return None if math.isnan(v) else round(v, 6)
    return v


def tuning(E: Path) -> dict:
    out = {"pruning": [], "params": {}}
    ps = pd.read_excel(E / "hyperparameter_tuning" / "results" / "test.xlsx", sheet_name="Pruning_Summary")
    for r in ps.to_dict("records"):
        out["pruning"].append({"model": SHORT.get(r["Model"], r["Model"]), "pruner": r["Pruner"].replace("Pruner", ""),
                               "trials": int(r["Trials"]), "completed": int(r["Completed"]), "pruned": int(r["Pruned"]),
                               "best_cv_rmse": clean(float(r["Best_CV_RMSE"])), "test_rmse": clean(float(r["Test_RMSE"])),
                               "seconds": clean(float(r["Tuning_Time_Seconds"]))})
    bp = json.loads((E / "hyperparameter_tuning" / "results" / "best_params.json").read_text())
    best: dict[str, tuple] = {}
    for key, v in bp.items():
        model, pruner = (s.strip() for s in key.split("|"))
        model = SHORT.get(model, model)
        if model not in best or v["cv_rmse"] < best[model][0]:
            best[model] = (v["cv_rmse"], pruner.replace("Pruner", ""), v["best_params"])
    for model, (_, pruner, params) in best.items():
        shown = {k: clean(val) for k, val in params.items() if k not in SKIP_PARAMS and not isinstance(val, (dict, list))}
        out["params"][model] = {"pruner": pruner, "params": shown}
    return out


def acp_lambda(E: Path, models: list[str]) -> dict:
    out = {}
    for m in models:
        f = E / "conformal_predictions_adaptive_coverage_policies" / "results" / f"{ACP_FILE.get(m, m)}.xlsx"
        if not f.exists():
            continue
        d = pd.read_excel(f, sheet_name="acp_lambda_comparison")
        out[m] = [{"lambda": int(r["lambda"]), "target": clean(float(r["Target_coverage"])),
                   "coverage": clean(float(r["test_coverage"])), "width": clean(float(r["width"]))} for r in d.to_dict("records")]
    return out


def main(datasets: list[str]) -> None:
    for ds in datasets:
        S = json.loads((SUMMARY / f"{ds}.json").read_text())
        E = folder(ds)
        extra = {"tuning": tuning(E), "acp_lambda": acp_lambda(E, list(S["acp"]))}
        (SUMMARY / f"{ds}_extra.json").write_text(json.dumps(extra, indent=1), encoding="utf-8")
        print(ds, len(extra["tuning"]["pruning"]), "pruning rows,", len(extra["acp_lambda"]), "ACP models")


if __name__ == "__main__":
    names = sys.argv[1:] or sorted(p.stem for p in SUMMARY.glob("*.json") if not p.stem.endswith("_extra"))
    main(names)
