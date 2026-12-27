"""Step 22 (Part 8B) - Fit the seven LOCKED models on all 1942 training rows and freeze their predictions for the 486 test rows.

AI-assisted code (Claude Code, Anthropic), written under the author's direction - see the repository README (AI use and contributions).

Input : data/processed/analysis_dataset.csv, data/processed/split_assignment.csv,
        tables/part8a_regularized_full_training.csv (locked hyperparameters),
        tables/part8a_ols_coefficients.csv, tables/part8a_regularized_coefficients.csv (readiness comparison only)
Output: data/processed/part8b_test_predictions.csv (frozen predictions, one row per test team-game)
        tables/part8b_model_settings.csv, tables/part8b_training_reference.csv, tables/part8b_fit_checks.csv

Usage : python scripts/22_part8b_fit_predict_test.py --dry-run   # readiness only: training rows, test features NOT read
        python scripts/22_part8b_fit_predict_test.py             # final: predictions for the test rows (run once)

All rules are fixed in the Part 8B pre-test lock record (the internal research log (not published)). Every learned quantity (team mean HHI, coding,
scaling, filter, PCA, coefficients) comes from the 1942 training rows only; test rows only receive fitted transformations.
The helper functions below are copied unchanged from scripts/21_part8a_modeling_cv.py.
"""
import hashlib
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import ElasticNet, Lasso, LinearRegression, Ridge
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parent.parent
T, P = ROOT / "tables", ROOT / "data/processed"
DRY_RUN = "--dry-run" in sys.argv

CATS = ["team_id", "opponent_id", "home_away"]
CONTEXT_NUM = ["rest_days", "opponent_rest_days", "three_point_attempt_rate", "active_players"]
SHOT = ["hhi_deviation", "top1_fga_share", "top2_fga_share", "n_shooters"]
FILTER_THRESHOLD, PCA_RETAIN = 0.90, 0.90
MODELS = ["M0", "M1", "M2", "M3", "M4", "M5", "M6"]

checks = []


def record_check(name, ok, detail=""):
    checks.append({"check": name, "status": "PASS" if ok else "FAIL", "detail": str(detail)})


# ------------------------------------------------------------------ helpers (identical to scripts/21)
def add_hhi_deviation(fit, apply):
    """HHI deviation of `apply` rows using team mean HHI learned from `fit` rows only."""
    team_mean = fit.groupby("team_id").hhi.mean()
    out = apply.copy()
    out["hhi_deviation"] = out.hhi - out.team_id.map(team_mean)
    if out.hhi_deviation.isna().any():
        raise ValueError("a team in the apply rows has no fitting rows")
    return out


def correlation_filter(fit):
    r = fit[SHOT].corr()
    kept = []
    for v in SHOT:
        if v == "hhi_deviation" or all(abs(r.loc[v, k]) < FILTER_THRESHOLD for k in kept):
            kept.append(v)
    return kept, r


def shot_pca(fit):
    scaler = StandardScaler().fit(fit[SHOT])
    pca = PCA().fit(scaler.transform(fit[SHOT]))
    cumulative = np.cumsum(pca.explained_variance_ratio_)
    k = int(np.argmax(cumulative >= PCA_RETAIN) + 1)
    signs = np.sign(pca.components_[np.arange(4), np.abs(pca.components_).argmax(axis=1)])
    return scaler, pca, k, signs


def numeric_block(model, fit, apply):
    info = {}
    if model == "M0":
        cols = CONTEXT_NUM
    elif model == "M2":
        kept, _ = correlation_filter(fit)
        cols, info["selected"] = CONTEXT_NUM + kept, kept
    elif model == "M3":
        scaler, pca, k, signs = shot_pca(fit)
        names = [f"PC{j + 1}" for j in range(k)]
        fit_pc = pd.DataFrame(pca.transform(scaler.transform(fit[SHOT]))[:, :k] * signs[:k], columns=names, index=fit.index)
        app_pc = pd.DataFrame(pca.transform(scaler.transform(apply[SHOT]))[:, :k] * signs[:k], columns=names, index=apply.index)
        info.update(k=k, explained=pca.explained_variance_ratio_)
        return pd.concat([fit[CONTEXT_NUM], fit_pc], axis=1), pd.concat([apply[CONTEXT_NUM], app_pc], axis=1), info
    else:
        cols = CONTEXT_NUM + SHOT
    return fit[cols].copy(), apply[cols].copy(), info


def reference_dummies(fit, apply):
    out = pd.DataFrame(index=apply.index)
    for cat in CATS:
        reference = "Away" if cat == "home_away" else fit[cat].min()
        for level in sorted(set(fit[cat]) - {reference}, key=str):
            out[f"{cat}={level}"] = (apply[cat] == level).astype(float)
    return out


def onehot_dummies(fit, apply):
    out = pd.DataFrame(index=apply.index)
    for cat in CATS:
        for level in sorted(set(fit[cat]), key=str):
            out[f"{cat}={level}"] = (apply[cat] == level).astype(float)
    return out


def regularized_design(fit, apply):
    fit_d, apply_d = add_hhi_deviation(fit, fit), add_hhi_deviation(fit, apply)
    X_fit = pd.concat([fit_d[CONTEXT_NUM + SHOT], onehot_dummies(fit_d, fit_d)], axis=1)
    X_apply = pd.concat([apply_d[CONTEXT_NUM + SHOT], onehot_dummies(fit_d, apply_d)], axis=1)
    constant = X_fit.columns[X_fit.std(ddof=0) == 0].tolist()
    X_fit, X_apply = X_fit.drop(columns=constant), X_apply.drop(columns=constant)
    scaler = StandardScaler().fit(X_fit)
    return scaler.transform(X_fit), scaler.transform(X_apply), fit_d.est_ortg.to_numpy(float), list(X_fit.columns), scaler, constant


def make_regularized(model, alpha, l1_ratio):
    if model == "M4":
        return Ridge(alpha=alpha)
    if model == "M5":
        return Lasso(alpha=alpha, max_iter=100_000, tol=1e-4)
    return ElasticNet(alpha=alpha, l1_ratio=l1_ratio, max_iter=100_000, tol=1e-4)


# ------------------------------------------------------------------ one function per model family: fit on `train`, predict `apply`
def fit_predict_ols(model, train, apply):
    train_d, apply_d = add_hhi_deviation(train, train), add_hhi_deviation(train, apply)     # team means from TRAINING rows only
    fit_num, apply_num, info = numeric_block(model, train_d, apply_d)
    X_fit = pd.concat([fit_num, reference_dummies(train_d, train_d)], axis=1)
    X_apply = pd.concat([apply_num, reference_dummies(train_d, apply_d)], axis=1)
    if np.linalg.matrix_rank(X_fit.assign(const=1.0).to_numpy()) != X_fit.shape[1] + 1:
        raise ValueError(f"{model}: OLS design is not full rank")
    ols = LinearRegression().fit(X_fit, train_d.est_ortg)
    info.update(n_predictors=X_fit.shape[1], coef=pd.Series(ols.coef_, index=X_fit.columns), n_conv_warnings=0)
    return ols.predict(X_apply), info


def fit_predict_regularized(model, train, apply, alpha, l1_ratio):
    X_fit, X_apply, y_fit, cols, _, constant = regularized_design(train, apply)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always", ConvergenceWarning)
        est = make_regularized(model, alpha, l1_ratio).fit(X_fit, y_fit)
    info = dict(n_predictors=len(cols), coef=pd.Series(est.coef_, index=cols), zero_variance_dropped=len(constant),
                n_conv_warnings=sum(issubclass(w.category, ConvergenceWarning) for w in caught))
    return est.predict(X_apply), info


# ================================================================== data (test FEATURES are read only in the final run)
split = pd.read_csv(P / "split_assignment.csv", dtype={"game_id": str})
analysis = pd.read_csv(P / "analysis_dataset.csv", dtype={"game_id": str})
eligible_keys = analysis.loc[analysis.model_eligible == 1, ["game_id", "team_id"]]
train_keys, test_keys = split.loc[split.split == "train", ["game_id", "team_id"]], split.loc[split.split == "test", ["game_id", "team_id"]]

record_check("split: 971 training games / 1942 rows", (train_keys.game_id.nunique(), len(train_keys)) == (971, 1942))
record_check("split: 243 test games / 486 rows", (test_keys.game_id.nunique(), len(test_keys)) == (243, 486))
record_check("split: no shared game ids", not (set(train_keys.game_id) & set(test_keys.game_id)))
record_check("split: both rows of every game in one set (2 rows per game)", bool(split.groupby("game_id").split.nunique().eq(1).all() and split.groupby("game_id").size().eq(2).all()))
record_check("split: no duplicated (game_id, team_id) keys", not split.duplicated(["game_id", "team_id"]).any())
record_check("split: covers exactly the 2428 model-eligible rows (none excluded unnecessarily)",
             len(split) == 2428 and set(map(tuple, split[["game_id", "team_id"]].values)) == set(map(tuple, eligible_keys.values)))

train = analysis.merge(train_keys, on=["game_id", "team_id"], how="inner")
train = train.drop(columns=["mean_team_hhi", "hhi_deviation"]).sort_values(["game_id", "team_id"]).reset_index(drop=True)
record_check("training rows complete for all model inputs", bool(train[CONTEXT_NUM + ["hhi", "top1_fga_share", "top2_fga_share", "n_shooters", "est_ortg"]].notna().all().all()))

hyper = pd.read_csv(T / "part8a_regularized_full_training.csv").set_index("model")
HYPER = {"M4": (float(hyper.at["M4", "alpha"]), None), "M5": (float(hyper.at["M5", "alpha"]), None),
         "M6": (float(hyper.at["M6", "alpha"]), float(hyper.at["M6", "l1_ratio"]))}
record_check("locked hyperparameters read exactly (not rounded)",
             HYPER == {"M4": (316.22776601683796, None), "M5": (0.1, None), "M6": (0.31622776601683794, 0.1)}, HYPER)

if DRY_RUN:
    apply = train.drop(columns=["est_ortg"])         # readiness: predict the training rows themselves
    print("DRY RUN: test features are not read")
else:
    test = analysis.merge(test_keys, on=["game_id", "team_id"], how="inner")
    test = test.drop(columns=["mean_team_hhi", "hhi_deviation"]).sort_values(["game_id", "team_id"]).reset_index(drop=True)
    observed = test[["game_id", "team_id", "team_abbr", "est_ortg"]].copy()      # attached only after all predictions exist
    apply = test.drop(columns=["est_ortg"])
    record_check("test rows: 486, all teams and opponents seen in training", len(apply) == 486 and set(apply.team_id) <= set(train.team_id)
                 and set(apply.opponent_id) <= set(train.opponent_id) and set(apply.home_away) <= set(train.home_away), sorted(set(apply.home_away)))
    record_check("test rows complete for all model inputs", bool(apply[CONTEXT_NUM + ["hhi", "top1_fga_share", "top2_fga_share", "n_shooters"]].notna().all().all()))

# ================================================================== fit on all 1942 training rows, predict `apply`
predictions, infos = {}, {}
for m in MODELS:
    if m in ["M0", "M1", "M2", "M3"]:
        predictions[m], infos[m] = fit_predict_ols(m, train, apply)
    else:
        predictions[m], infos[m] = fit_predict_regularized(m, train, apply, *HYPER[m])

# ------------------------------------------------------------------ readiness checks against Part 8A records
team_mean_train = train.groupby("team_id").hhi.mean()
apply_dev = add_hhi_deviation(train, apply)
record_check("HHI deviation of applied rows uses TRAINING team means", bool(np.allclose(apply_dev.hhi_deviation, apply.hhi - apply.team_id.map(team_mean_train))))
record_check("M2 retained set = expected (HHI dev, top-1, n shooters)", infos["M2"]["selected"] == ["hhi_deviation", "top1_fga_share", "n_shooters"], infos["M2"]["selected"])
record_check("M3 retained components = 2 (Part 7: 93.8 %)", infos["M3"]["k"] == 2 and abs(np.cumsum(infos["M3"]["explained"])[1] - 0.938) < 0.001,
             f"k = {infos['M3']['k']}, cumulative = {np.cumsum(infos['M3']['explained'])[1]:.4f}")
record_check("M0 and M1 differ only in the 4 shot columns", infos["M1"]["n_predictors"] - infos["M0"]["n_predictors"] == 4
             and set(infos["M1"]["coef"].index) - set(infos["M0"]["coef"].index) == set(SHOT))
ols_ref = pd.read_csv(T / "part8a_ols_coefficients.csv")
ols_ref = ols_ref[ols_ref.model == "M1"].set_index("term")
units = {"hhi_deviation": 0.01, "top1_fga_share": 0.05, "top2_fga_share": 0.05, "n_shooters": 1, "three_point_attempt_rate": 0.05, "home_away=Home": 1}
record_check("M1 OLS coefficients reproduce Part 8A (full-training fit)",
             all(abs(infos["M1"]["coef"][t] * u - ols_ref.at[t, "coef_per_unit"]) < 1e-8 for t, u in units.items()))
reg_ref = pd.read_csv(T / "part8a_regularized_coefficients.csv")
record_check("M4-M6 standardized coefficients reproduce Part 8A (full-training fit)", all(
    abs(infos[m]["coef"][r.term] - r.coef_standardized) < 1e-7 for m in ["M4", "M5", "M6"] for r in reg_ref[reg_ref.model == m].itertuples()))
record_check("no convergence warnings, no zero-variance columns", sum(infos[m]["n_conv_warnings"] for m in MODELS) == 0
             and all(infos[m].get("zero_variance_dropped", 0) == 0 for m in MODELS))
record_check("one finite prediction per model per applied row", all(np.isfinite(predictions[m]).all() and len(predictions[m]) == len(apply) for m in MODELS))

settings = pd.DataFrame([dict(model=m, n_predictors=infos[m]["n_predictors"],
                              alpha=HYPER[m][0] if m in HYPER else np.nan, l1_ratio=HYPER[m][1] if m in HYPER and HYPER[m][1] is not None else np.nan,
                              detail={"M2": "retained: " + ", ".join(infos["M2"]["selected"]),
                                      "M3": f"k = {infos['M3']['k']} components, cumulative {np.cumsum(infos['M3']['explained'])[infos['M3']['k'] - 1]:.4f}"}.get(m, ""),
                              n_nonzero_coef=int((infos[m]["coef"].abs() > 1e-12).sum())) for m in MODELS])

if DRY_RUN:
    in_sample = {m: float(np.sqrt(np.mean((train.est_ortg - predictions[m]) ** 2))) for m in MODELS}
    print(pd.DataFrame(checks).to_string(index=False))
    print("in-sample (training) RMSE, readiness only:", {m: round(v, 3) for m, v in in_sample.items()})
    print(settings.to_string(index=False))
    sys.exit(1 if any(c["status"] == "FAIL" for c in checks) else 0)

# ================================================================== freeze the test predictions
if any(c["status"] == "FAIL" for c in checks):
    pd.DataFrame(checks).to_csv(T / "part8b_fit_checks.csv", index=False)
    sys.exit("readiness check failed - test predictions NOT written")
frozen = apply[["game_id", "team_id", "team_abbr"]].copy()
for m in MODELS:
    frozen[f"pred_{m}"] = predictions[m]
frozen = frozen.merge(observed, on=["game_id", "team_id", "team_abbr"], how="left", validate="one_to_one")
frozen = frozen[["game_id", "team_id", "team_abbr", "est_ortg"] + [f"pred_{m}" for m in MODELS]]
record_check("frozen table: 486 rows, identical test ids for all models, observed outcome attached", len(frozen) == 486 and frozen.est_ortg.notna().all()
             and not frozen.duplicated(["game_id", "team_id"]).any())
frozen.to_csv(P / "part8b_test_predictions.csv", index=False)
digest = hashlib.sha256((P / "part8b_test_predictions.csv").read_bytes()).hexdigest()
settings.to_csv(T / "part8b_model_settings.csv", index=False)
pd.DataFrame([dict(item="training mean of est_ortg (1942 rows)", value=float(train.est_ortg.mean())),
              dict(item="training rows", value=len(train)), dict(item="test rows", value=len(frozen)),
              dict(item="SHA-256 of part8b_test_predictions.csv", value=digest)]).to_csv(T / "part8b_training_reference.csv", index=False)
pd.DataFrame(checks).to_csv(T / "part8b_fit_checks.csv", index=False)
print(pd.DataFrame(checks).status.value_counts().to_dict(), "frozen predictions sha256:", digest)
