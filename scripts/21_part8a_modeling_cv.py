"""Step 21 (Part 8A) - Statistical modelling, regularization and grouped cross-validation on the TRAINING sample.

AI-assisted code (Claude Code, Anthropic), written under the author's direction - see the repository README (AI use and contributions).

Input : data/processed/analysis_dataset.csv, data/processed/split_assignment.csv (training rows; test rows are never read
        beyond their ids), data/processed/mcar_mask_train_seed411.csv (Part 4 seed-411 mask; only for M1-IMP)
Output: data/processed/part8a_outer_folds.csv, data/processed/part8a_oof_predictions.csv
        tables/part8a_*.csv (performance, fold metrics, comparisons, tuning, M2/M3 by fold, imputation sensitivity,
        diagnostics, coefficients, checks), tables/part8b_proposed_spec.csv
        figures/fig15_model_comparison, fig16_oof_observed_vs_predicted, fig17_ols_diagnostics, fig18_coefficients_tuning
        (PNG 300 DPI + PDF)

All decisions (models, encodings, CV, grids, rules) were written in the Part 8A pre-analysis record (the internal research log (not published))
before any result of this script was produced. The test set is NOT opened here (Part 8B needs Enes's approval).

Reading guide
  1. data + outer folds                      5. imputation sensitivity (M1-IMP)
  2. preprocessing helpers (fold-specific)   6. metrics and comparisons
  3. OLS models M0-M3 (outer CV)             7. full-training diagnostics and coefficients
  4. Ridge / Lasso / Elastic Net (nested CV) 8. figures, Part 8B proposal, checks
"""
import warnings
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import statsmodels.api as sm
from scipy import stats
from sklearn.decomposition import PCA
from sklearn.exceptions import ConvergenceWarning
from sklearn.impute import IterativeImputer
from sklearn.linear_model import BayesianRidge, ElasticNet, Lasso, LinearRegression, Ridge
from sklearn.model_selection import GroupKFold
from sklearn.preprocessing import StandardScaler
from statsmodels.nonparametric.smoothers_lowess import lowess
from statsmodels.stats.diagnostic import het_breuschpagan
from statsmodels.stats.outliers_influence import variance_inflation_factor

ROOT = Path(__file__).resolve().parent.parent
T, F, P = ROOT / "tables", ROOT / "figures", ROOT / "data/processed"

# ------------------------------------------------------------------ fixed decisions (pre-analysis record)
CATS = ["team_id", "opponent_id", "home_away"]
CONTEXT_NUM = ["rest_days", "opponent_rest_days", "three_point_attempt_rate", "active_players"]
SHOT = ["hhi_deviation", "top1_fga_share", "top2_fga_share", "n_shooters"]
IMP_VARS = ["hhi", "top1_fga_share", "top2_fga_share", "n_shooters", "active_players", "three_point_attempt_rate"]
FILTER_THRESHOLD, PCA_RETAIN = 0.90, 0.90
OUTER_SEED, INNER_SEED, N_OUTER, N_INNER = 411, 412, 5, 3
PRACTICAL_RMSE = 0.10          # ORtg points per 100 possessions; pragmatic threshold, not a test
GRIDS = {
    "M4": {"alpha": list(10 ** np.arange(-1, 5.01, 0.5)), "l1_ratio": [None]},          # Ridge (sum-of-squares loss)
    "M5": {"alpha": list(10 ** np.arange(-3, 1.01, 0.5)), "l1_ratio": [None]},          # Lasso (1/2n loss)
    "M6": {"alpha": list(10 ** np.arange(-3, 2.01, 0.5)), "l1_ratio": [0.1, 0.5, 0.9]},  # Elastic Net (1/2n loss)
}
ORIGINAL_GRIDS = {m: dict(g, alpha=list(g["alpha"])) for m, g in GRIDS.items()}
MODEL_NAME = {"M0": "M0 Context OLS", "M1": "M1 Full OLS", "M2": "M2 Filtered OLS", "M3": "M3 PCR (OLS)",
              "M4": "M4 Ridge", "M5": "M5 Lasso", "M6": "M6 Elastic Net", "M1-IMP": "M1-IMP (imputed fitting data)"}
OLS_MODELS, REG_MODELS = ["M0", "M1", "M2", "M3"], ["M4", "M5", "M6"]
LABEL = {"hhi_deviation": "HHI deviation", "top1_fga_share": "Top-1 share", "top2_fga_share": "Top-2 share", "n_shooters": "N shooters",
         "active_players": "Active players", "three_point_attempt_rate": "3PA rate", "rest_days": "Rest days", "opponent_rest_days": "Opp. rest days"}

checks = []


def record_check(name, ok, detail=""):
    checks.append({"check": name, "status": "PASS" if ok else "FAIL", "detail": str(detail)})


# =================================================================== 1. data + outer folds
split = pd.read_csv(P / "split_assignment.csv", dtype={"game_id": str})
train_keys = split.loc[split.split == "train", ["game_id", "team_id"]]
test_game_ids = set(split.loc[split.split == "test", "game_id"])          # ids only, for the separation check
analysis = pd.read_csv(P / "analysis_dataset.csv", dtype={"game_id": str})
train = analysis.merge(train_keys, on=["game_id", "team_id"], how="inner")
del analysis
# Season-wide centring must never be used here: drop it so it cannot leak into any design.
train = train.drop(columns=["mean_team_hhi", "hhi_deviation"]).sort_values(["game_id", "team_id"]).reset_index(drop=True)
y_all = train.est_ortg.to_numpy(float)

record_check("training sample: 971 games / 1942 rows / 30 teams", (train.game_id.nunique(), len(train), train.team_id.nunique()) == (971, 1942, 30))
record_check("no training game id is a test game id (ids only)", not (set(train.game_id) & test_game_ids))
record_check("both rows of every training game present", bool(train.groupby("game_id").size().eq(2).all()))
record_check("all model inputs complete in the original training data", bool(train[CONTEXT_NUM + ["hhi", "top1_fga_share", "top2_fga_share", "n_shooters", "est_ortg"]].notna().all().all()))

outer_splits = list(GroupKFold(n_splits=N_OUTER, shuffle=True, random_state=OUTER_SEED).split(train, groups=train.game_id))
fold_of_row = np.empty(len(train), int)
for k, (_, val_idx) in enumerate(outer_splits):
    fold_of_row[val_idx] = k + 1
folds_out = train[["game_id", "team_id", "team_abbr"]].assign(outer_fold=fold_of_row)
folds_out.to_csv(P / "part8a_outer_folds.csv", index=False)

rep_rows = []
for k, (fit_idx, val_idx) in enumerate(outer_splits, start=1):
    fit, val = train.iloc[fit_idx], train.iloc[val_idx]
    rep_rows.append(dict(outer_fold=k, n_fit=len(fit), n_val=len(val), games_val=val.game_id.nunique(),
                         shared_game_ids=len(set(fit.game_id) & set(val.game_id)),
                         teams_in_fit=fit.team_id.nunique(), opponents_in_fit=fit.opponent_id.nunique(),
                         min_rows_per_team_fit=int(fit.team_id.value_counts().min()), min_rows_per_team_val=int(val.team_id.value_counts().min()),
                         min_rows_per_opponent_val=int(val.opponent_id.value_counts().min()), teams_in_val=val.team_id.nunique(),
                         undetermined_fit=int((fit.home_away == "Undetermined").sum()), undetermined_val=int((val.home_away == "Undetermined").sum())))
fold_rep = pd.DataFrame(rep_rows)
fold_rep.to_csv(T / "part8a_fold_representation.csv", index=False)
record_check("outer folds: no shared game_id between fitting and validation", bool((fold_rep.shared_game_ids == 0).all()))
record_check("outer folds: both rows of each game in the same fold", bool(folds_out.groupby("game_id").outer_fold.nunique().eq(1).all()))
record_check("outer folds: every row validated exactly once", sorted(np.concatenate([v for _, v in outer_splits]).tolist()) == list(range(len(train))))
record_check("outer folds: all 30 teams and opponents in every fitting set", bool((fold_rep.teams_in_fit == 30).all() and (fold_rep.opponents_in_fit == 30).all()),
             f"min rows per team in validation = {fold_rep.min_rows_per_team_val.min()}")


# =================================================================== 2. preprocessing helpers (always: learn on `fit`, apply to `apply`)
def add_hhi_deviation(fit, apply):
    """HHI deviation of `apply` rows using team mean HHI learned from `fit` rows only."""
    team_mean = fit.groupby("team_id").hhi.mean()
    out = apply.copy()
    out["hhi_deviation"] = out.hhi - out.team_id.map(team_mean)
    if out.hhi_deviation.isna().any():
        raise ValueError("a team in the apply rows has no fitting rows")
    return out


def correlation_filter(fit):
    """Part 7 redundancy filter, refit on the fitting rows: keep a candidate if |r| < 0.90 with every kept one."""
    r = fit[SHOT].corr()
    kept = []
    for v in SHOT:
        if v == "hhi_deviation" or all(abs(r.loc[v, k]) < FILTER_THRESHOLD for k in kept):
            kept.append(v)
    return kept, r


def shot_pca(fit):
    """StandardScaler + PCA on the 4 original shot variables, fitted on `fit`; k = smallest with cumulative >= 90 %."""
    scaler = StandardScaler().fit(fit[SHOT])
    pca = PCA().fit(scaler.transform(fit[SHOT]))
    cumulative = np.cumsum(pca.explained_variance_ratio_)
    k = int(np.argmax(cumulative >= PCA_RETAIN) + 1)
    signs = np.sign(pca.components_[np.arange(4), np.abs(pca.components_).argmax(axis=1)])   # largest |coefficient| positive
    return scaler, pca, k, signs


def numeric_block(model, fit, apply):
    """Numeric predictor columns of a model (hhi_deviation already computed with the fitting means). Returns fit/apply frames + info."""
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
        info.update(k=k, explained=pca.explained_variance_ratio_, coefficients=pca.components_ * signs[:, None])
        return pd.concat([fit[CONTEXT_NUM], fit_pc], axis=1), pd.concat([apply[CONTEXT_NUM], app_pc], axis=1), info
    else:                                   # M1, M4, M5, M6
        cols = CONTEXT_NUM + SHOT
    return fit[cols].copy(), apply[cols].copy(), info


def reference_dummies(fit, apply):
    """OLS coding: reference levels = smallest team_id / opponent_id among fitting rows, venue 'Away'. Unseen level -> all zeros."""
    out = pd.DataFrame(index=apply.index)
    for cat in CATS:
        reference = "Away" if cat == "home_away" else fit[cat].min()
        for level in sorted(set(fit[cat]) - {reference}, key=str):
            out[f"{cat}={level}"] = (apply[cat] == level).astype(float)
    return out


def onehot_dummies(fit, apply):
    """Regularized coding: symmetric full one-hot for every level seen in the fitting rows (no reference level)."""
    out = pd.DataFrame(index=apply.index)
    for cat in CATS:
        for level in sorted(set(fit[cat]), key=str):
            out[f"{cat}={level}"] = (apply[cat] == level).astype(float)
    return out


def ols_fit_predict(model, fit, apply):
    """Fold-specific preprocessing + OLS. Returns predictions for `apply` and info."""
    fit_d, apply_d = add_hhi_deviation(fit, fit), add_hhi_deviation(fit, apply)
    fit_num, apply_num, info = numeric_block(model, fit_d, apply_d)
    X_fit = pd.concat([fit_num, reference_dummies(fit_d, fit_d)], axis=1)
    X_apply = pd.concat([apply_num, reference_dummies(fit_d, apply_d)], axis=1)
    if np.linalg.matrix_rank(X_fit.assign(const=1.0).to_numpy()) != X_fit.shape[1] + 1:
        raise ValueError(f"{model}: OLS design is not full rank")
    ols = LinearRegression().fit(X_fit, fit_d.est_ortg)
    info["n_predictors"] = X_fit.shape[1]
    return ols.predict(X_apply), info


def regularized_design(fit, apply):
    """M1 information, full one-hot, StandardScaler fitted on `fit` (dummies included). Drops zero-variance columns."""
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


def fit_regularized(model, alpha, l1_ratio, X_fit, y_fit):
    """Fit one penalized model; returns the estimator and the number of convergence warnings."""
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always", ConvergenceWarning)
        est = make_regularized(model, alpha, l1_ratio).fit(X_fit, y_fit)
    return est, sum(issubclass(w.category, ConvergenceWarning) for w in caught)


def rmse(y, p):
    return float(np.sqrt(np.mean((np.asarray(y) - np.asarray(p)) ** 2)))


def tune(model, fit, inner_seed=INNER_SEED, n_inner=N_INNER):
    """Inner grouped CV on the `fit` rows only. Every inner fit relearns team means, encoding and scaling. Returns curve + choice."""
    grid = [(a, l) for l in GRIDS[model]["l1_ratio"] for a in GRIDS[model]["alpha"]]
    inner_pred = {g: np.full(len(fit), np.nan) for g in grid}
    n_warn = 0
    for in_fit_idx, in_val_idx in GroupKFold(n_splits=n_inner, shuffle=True, random_state=inner_seed).split(fit, groups=fit.game_id):
        X_f, X_v, y_f, *_ = regularized_design(fit.iloc[in_fit_idx], fit.iloc[in_val_idx])
        for alpha, l1 in grid:
            est, w = fit_regularized(model, alpha, l1, X_f, y_f)
            inner_pred[(alpha, l1)][in_val_idx] = est.predict(X_v)
            n_warn += w
    curve = pd.DataFrame([dict(alpha=a, l1_ratio=l, inner_rmse=rmse(fit.est_ortg, inner_pred[(a, l)])) for a, l in grid])
    best_rmse = curve.inner_rmse.min()
    tied = curve[curve.inner_rmse <= best_rmse + 1e-9]
    choice = tied.sort_values(["alpha", "l1_ratio"], ascending=False, na_position="last").iloc[0]     # tie -> larger alpha (simpler)
    return curve, choice, n_warn


# =================================================================== 3. OLS models M0-M3 (outer CV)
oof = {m: np.full(len(train), np.nan) for m in OLS_MODELS + REG_MODELS + ["M1-IMP"]}
n_predictors = {m: [] for m in oof}
m2_rows, m3_rows = [], []
for k, (fit_idx, val_idx) in enumerate(outer_splits, start=1):
    fit, val = train.iloc[fit_idx], train.iloc[val_idx]
    for model in OLS_MODELS:
        pred, info = ols_fit_predict(model, fit, val)
        oof[model][val_idx] = pred
        n_predictors[model].append(info["n_predictors"])
        if model == "M2":
            _, r = correlation_filter(add_hhi_deviation(fit, fit))
            m2_rows.append(dict(outer_fold=k, selected=", ".join(info["selected"]), n_selected=len(info["selected"]),
                                excluded=", ".join(v for v in SHOT if v not in info["selected"]),
                                r_top1_top2=r.loc["top1_fga_share", "top2_fga_share"], r_hhidev_top2=r.loc["hhi_deviation", "top2_fga_share"],
                                r_hhidev_top1=r.loc["hhi_deviation", "top1_fga_share"], n_predictors=info["n_predictors"]))
        if model == "M3":
            ev = info["explained"]
            m3_rows.append(dict(outer_fold=k, k_retained=info["k"], ev_PC1=ev[0], ev_PC2=ev[1], ev_PC3=ev[2], ev_PC4=ev[3],
                                cumulative_retained=float(np.cumsum(ev)[info["k"] - 1]),
                                **{f"PC1_coef_{v}": c for v, c in zip(SHOT, info["coefficients"][0])},
                                **{f"PC2_coef_{v}": c for v, c in zip(SHOT, info["coefficients"][1])}, n_predictors=info["n_predictors"]))
pd.DataFrame(m2_rows).to_csv(T / "part8a_m2_selection_by_fold.csv", index=False)
pd.DataFrame(m3_rows).to_csv(T / "part8a_m3_pca_by_fold.csv", index=False)

# =================================================================== 4. Ridge / Lasso / Elastic Net (nested grouped CV)
tuning_rows, curve_rows, grid_events = [], [], []
for model in REG_MODELS:
    for attempt in range(3):                       # at most 2 pre-specified grid extensions
        rows, curves, preds, npred = [], [], np.full(len(train), np.nan), []
        for k, (fit_idx, val_idx) in enumerate(outer_splits, start=1):
            fit, val = train.iloc[fit_idx], train.iloc[val_idx]
            curve, choice, inner_warn = tune(model, fit)
            X_f, X_v, y_f, cols, _, constant = regularized_design(fit, val)
            l1 = None if pd.isna(choice.l1_ratio) else float(choice.l1_ratio)
            est, outer_warn = fit_regularized(model, float(choice.alpha), l1, X_f, y_f)
            preds[val_idx] = est.predict(X_v)
            npred.append(len(cols))
            grid_a = GRIDS[model]["alpha"]
            rows.append(dict(model=model, outer_fold=k, alpha=float(choice.alpha), l1_ratio=l1, inner_rmse=float(choice.inner_rmse),
                             at_lower_bound=bool(np.isclose(choice.alpha, min(grid_a))), at_upper_bound=bool(np.isclose(choice.alpha, max(grid_a))),
                             n_columns=len(cols), n_nonzero=int(np.sum(np.abs(est.coef_) > 1e-12)), zero_variance_dropped=len(constant),
                             convergence_warnings_inner=inner_warn, convergence_warnings_outer=outer_warn, grid_attempt=attempt))
            curves.append(curve.assign(model=model, outer_fold=k))
        fold_choices = pd.DataFrame(rows)
        lower = fold_choices.at_lower_bound.any()
        upper = (fold_choices.at_upper_bound & (fold_choices.n_nonzero > 0)).any()
        if (lower or upper) and attempt < 2:
            step = 0.5
            a = GRIDS[model]["alpha"]
            if lower:
                GRIDS[model]["alpha"] = sorted(set(a) | {min(a) * 10 ** (-step * j) for j in (1, 2)})
            if upper:
                GRIDS[model]["alpha"] = sorted(set(GRIDS[model]["alpha"]) | {max(a) * 10 ** (step * j) for j in (1, 2)})
            grid_events.append(dict(model=model, attempt=attempt, reason=("lower" if lower else "") + (" upper" if upper else ""),
                                    new_min=min(GRIDS[model]["alpha"]), new_max=max(GRIDS[model]["alpha"])))
            continue
        break
    oof[model], n_predictors[model] = preds, npred
    tuning_rows.append(fold_choices)
    curve_rows.append(pd.concat(curves))
tuning = pd.concat(tuning_rows, ignore_index=True)
tuning.to_csv(T / "part8a_tuning_by_fold.csv", index=False)
pd.concat(curve_rows, ignore_index=True).to_csv(T / "part8a_inner_cv_curves.csv", index=False)
grid_doc = pd.DataFrame([dict(model=m, estimator=MODEL_NAME[m], prespecified_alpha_min=min(ORIGINAL_GRIDS[m]["alpha"]), prespecified_alpha_max=max(ORIGINAL_GRIDS[m]["alpha"]),
                              prespecified_n_alpha=len(ORIGINAL_GRIDS[m]["alpha"]), final_alpha_min=min(GRIDS[m]["alpha"]), final_alpha_max=max(GRIDS[m]["alpha"]),
                              l1_ratio=", ".join(str(x) for x in GRIDS[m]["l1_ratio"] if x is not None) or "-",
                              objective={"M4": "||y - Xb||^2 + alpha ||b||_2^2", "M5": "(1/2n)||y - Xb||^2 + alpha ||b||_1",
                                         "M6": "(1/2n)||y - Xb||^2 + alpha l1 ||b||_1 + 0.5 alpha (1 - l1) ||b||_2^2"}[m],
                              extensions=len([e for e in grid_events if e["model"] == m])) for m in REG_MODELS])
grid_doc.to_csv(T / "part8a_tuning_grid.csv", index=False)
pd.DataFrame(grid_events, columns=["model", "attempt", "reason", "new_min", "new_max"]).to_csv(T / "part8a_grid_extensions.csv", index=False)

# =================================================================== 5. imputation sensitivity (M1-IMP)
mask = pd.read_csv(P / "mcar_mask_train_seed411.csv", dtype={"game_id": str})
mask = mask[mask.variable.isin(IMP_VARS)]
row_pos = pd.Series(np.arange(len(train)), index=pd.MultiIndex.from_frame(train[["game_id", "team_id"]]))
mask["row"] = row_pos.loc[list(zip(mask.game_id, mask.team_id))].to_numpy()
record_check("mask positions all inside the training rows and original values match", bool(np.allclose(
    [train.at[r, v] for r, v in zip(mask.row, mask.variable)], mask.original_value)))
n_cells_imp, n_masked_imp = len(train) * len(IMP_VARS), len(mask)

imp_fold_rows, bound_rows = [], []
for k, (fit_idx, val_idx) in enumerate(outer_splits, start=1):
    fit, val = train.iloc[fit_idx].copy(), train.iloc[val_idx]
    fold_mask = mask[mask.row.isin(fit_idx)]
    masked_fit = fit.copy()
    for r, v in zip(fold_mask.row, fold_mask.variable):
        masked_fit.at[r, v] = np.nan                       # hide the true value; it is never shown to the imputer
    scaler = StandardScaler().fit(masked_fit[IMP_VARS])     # NaN ignored when fitting
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always", ConvergenceWarning)
        imputer = IterativeImputer(estimator=BayesianRidge(), max_iter=10, tol=1e-3, initial_strategy="median", imputation_order="ascending",
                                   sample_posterior=False, random_state=OUTER_SEED).fit(scaler.transform(masked_fit[IMP_VARS]))
        completed = scaler.inverse_transform(imputer.transform(scaler.transform(masked_fit[IMP_VARS])))
    imputed_fit = fit.copy()
    imputed_fit[IMP_VARS] = completed                       # observed cells are returned unchanged by the imputer
    record_check(f"M1-IMP fold {k}: observed cells unchanged, est_ortg untouched",
                 bool(np.allclose(imputed_fit[IMP_VARS].to_numpy()[~masked_fit[IMP_VARS].isna().to_numpy()], fit[IMP_VARS].to_numpy()[~masked_fit[IMP_VARS].isna().to_numpy()])
                      and (imputed_fit.est_ortg.values == fit.est_ortg.values).all()))
    pred, _ = ols_fit_predict("M1", imputed_fit, val)       # validation rows: original complete data; team means from imputed fit rows
    oof["M1-IMP"][val_idx] = pred
    n_predictors["M1-IMP"].append(n_predictors["M1"][k - 1])
    imp_fold_rows.append(dict(outer_fold=k, fit_rows=len(fit), eligible_cells_fit=len(fit) * len(IMP_VARS), masked_cells_fit=len(fold_mask),
                              masked_fraction_fit=len(fold_mask) / (len(fit) * len(IMP_VARS)), rows_with_any_imputed=fold_mask.row.nunique(),
                              imputer_iterations=int(imputer.n_iter_), convergence_warnings=sum(issubclass(w.category, ConvergenceWarning) for w in caught),
                              **{f"masked_{v}": int((fold_mask.variable == v).sum()) for v in IMP_VARS}))
    # bound / structure checks on rows that received at least one imputed value (reported, never corrected)
    rows = imputed_fit.loc[sorted(fold_mask.row.unique())]
    cell_vals = {v: imputed_fit.loc[fold_mask.row[fold_mask.variable == v], v] for v in IMP_VARS}
    tests = {
        "imputed shares/rates outside [0, 1]": sum(int(((cell_vals[v] < 0) | (cell_vals[v] > 1)).sum()) for v in ["hhi", "top1_fga_share", "top2_fga_share", "three_point_attempt_rate"]),
        "imputed negative values (any variable)": sum(int((cell_vals[v] < 0).sum()) for v in IMP_VARS),
        "imputed n_shooters not an integer": int((np.abs(cell_vals["n_shooters"] - np.round(cell_vals["n_shooters"])) > 1e-9).sum()),
        "imputed active_players not an integer": int((np.abs(cell_vals["active_players"] - np.round(cell_vals["active_players"])) > 1e-9).sum()),
        "row: top1 > top2": int((rows.top1_fga_share > rows.top2_fga_share + 1e-12).sum()),
        "row: top2 > 2 * top1": int((rows.top2_fga_share > 2 * rows.top1_fga_share + 1e-12).sum()),
        "row: hhi > top1": int((rows.hhi > rows.top1_fga_share + 1e-12).sum()),
        "row: hhi < top1^2": int((rows.hhi < rows.top1_fga_share ** 2 - 1e-12).sum()),
        "row: hhi < 1 / n_shooters": int((rows.hhi < 1 / rows.n_shooters - 1e-12).sum()),
        "row: n_shooters > active_players": int((rows.n_shooters > rows.active_players + 1e-12).sum()),
    }
    for name, count in tests.items():
        n_checked = len(rows) if name.startswith("row") else (len(cell_vals["n_shooters"]) if "n_shooters" in name else
                                                               len(cell_vals["active_players"]) if "active_players" in name else
                                                               sum(len(cell_vals[v]) for v in (IMP_VARS if "any" in name else ["hhi", "top1_fga_share", "top2_fga_share", "three_point_attempt_rate"])))
        bound_rows.append(dict(outer_fold=k, check=name, n_violations=count, n_checked=n_checked))
imp_folds = pd.DataFrame(imp_fold_rows)
imp_folds.to_csv(T / "part8a_imputation_mask_by_fold.csv", index=False)
bounds = pd.DataFrame(bound_rows)
bounds.groupby("check", sort=False)[["n_violations", "n_checked"]].sum().reset_index().to_csv(T / "part8a_imputation_bound_checks.csv", index=False)


# =================================================================== 6. metrics and comparisons
def metric_set(y, p):
    resid = y - p
    return dict(rmse=float(np.sqrt(np.mean(resid ** 2))), mae=float(np.mean(np.abs(resid))), r2=float(1 - np.sum(resid ** 2) / np.sum((y - y.mean()) ** 2)))


for m, p in oof.items():
    record_check(f"{m}: exactly one finite OOF prediction for each of the 1942 rows", bool(np.isfinite(p).all()) and len(p) == len(train))

fold_rows = []
for m, p in oof.items():
    for k in range(1, N_OUTER + 1):
        sel = fold_of_row == k
        fold_rows.append(dict(model=m, outer_fold=k, n_val=int(sel.sum()), **metric_set(y_all[sel], p[sel]), n_predictors=n_predictors[m][k - 1]))
fold_metrics = pd.DataFrame(fold_rows)
fold_metrics.to_csv(T / "part8a_fold_metrics.csv", index=False)


def hyper_text(m):
    if m not in REG_MODELS:
        return "-"
    t = tuning[tuning.model == m]
    alphas = ", ".join(f"{a:.3g}" for a in t.alpha)
    return f"alpha by fold: {alphas}" + (f"; l1_ratio: {', '.join(f'{x:g}' for x in t.l1_ratio)}" if m == "M6" else "")


perf_rows = []
for m, p in oof.items():
    fm = fold_metrics[fold_metrics.model == m]
    perf_rows.append(dict(model=m, name=MODEL_NAME[m], **{f"pooled_{k}": v for k, v in metric_set(y_all, p).items()},
                          fold_rmse_mean=fm.rmse.mean(), fold_rmse_sd=fm.rmse.std(ddof=1), fold_mae_mean=fm.mae.mean(), fold_r2_mean=fm.r2.mean(),
                          predictors_by_fold=", ".join(str(x) for x in n_predictors[m]), hyperparameters=hyper_text(m),
                          in_main_ranking=m != "M1-IMP"))
perf = pd.DataFrame(perf_rows)
ranked = perf[perf.in_main_ranking].sort_values("pooled_rmse")
perf["rank_pooled_rmse"] = perf.model.map({m: i + 1 for i, m in enumerate(ranked.model)})
perf.to_csv(T / "part8a_performance.csv", index=False)
P_ = perf.set_index("model")


def compare(label, base, alt):
    fb, fa = fold_metrics[fold_metrics.model == base].rmse.to_numpy(), fold_metrics[fold_metrics.model == alt].rmse.to_numpy()
    d_fold = fb - fa
    d = P_.at[base, "pooled_rmse"] - P_.at[alt, "pooled_rmse"]
    return dict(comparison=label, base=base, alternative=alt, rmse_base=P_.at[base, "pooled_rmse"], rmse_alt=P_.at[alt, "pooled_rmse"],
                delta_rmse_base_minus_alt=d, relative_rmse_improvement_pct=100 * d / P_.at[base, "pooled_rmse"],
                delta_mae_base_minus_alt=P_.at[base, "pooled_mae"] - P_.at[alt, "pooled_mae"], delta_r2_alt_minus_base=P_.at[alt, "pooled_r2"] - P_.at[base, "pooled_r2"],
                fold_delta_rmse=", ".join(f"{x:+.3f}" for x in d_fold), folds_alt_better=int((d_fold > 0).sum()),
                fold_delta_mean=d_fold.mean(), fold_delta_sd=d_fold.std(ddof=1))


comparisons = pd.DataFrame([compare("M1 vs M0 (primary, RQ2)", "M0", "M1")]
                           + [compare(f"{m} vs M1", "M1", m) for m in ["M2", "M3", "M4", "M5", "M6"]]
                           + [compare(f"{m} vs M0", "M0", m) for m in ["M2", "M3", "M4", "M5", "M6"]]
                           + [compare("M1-IMP vs M1-COMPLETE (imputation sensitivity)", "M1", "M1-IMP")])
primary = comparisons.iloc[0]
if primary.delta_rmse_base_minus_alt >= PRACTICAL_RMSE and primary.folds_alt_better >= 4:
    rq2_category = "(a) consistent, practically noticeable improvement"
elif primary.delta_rmse_base_minus_alt > 0:
    rq2_category = "(b) no practically meaningful improvement (small and/or inconsistent)"
else:
    rq2_category = "(c) no improvement"
comparisons["prespecified_category"] = ""
comparisons.loc[0, "prespecified_category"] = rq2_category
imp_row = comparisons.index[comparisons.alternative == "M1-IMP"][0]
imp_rel_change = 100 * (comparisons.at[imp_row, "rmse_alt"] - comparisons.at[imp_row, "rmse_base"]) / comparisons.at[imp_row, "rmse_base"]
comparisons.loc[imp_row, "prespecified_category"] = ("|relative RMSE change| < 1 %: practically small sensitivity under this design" if abs(imp_rel_change) < 1
                                                     else "|relative RMSE change| >= 1 %: noticeable sensitivity")
comparisons.to_csv(T / "part8a_comparisons.csv", index=False)

best_ols = perf[perf.model.isin(["M1", "M2", "M3"])].sort_values("pooled_rmse").model.iloc[0]
best_all = ranked.model.iloc[0]
ols_spread = perf[perf.model.isin(["M1", "M2", "M3"])].pooled_rmse.agg(lambda s: s.max() - s.min())
all_spread = ranked.pooled_rmse.max() - ranked.pooled_rmse.min()

imp_summary = pd.DataFrame([dict(item="eligible cells (1942 rows x 6 M1 variables)", value=n_cells_imp),
                            dict(item="masked cells in these 6 variables (seed-411 mask)", value=n_masked_imp),
                            dict(item="masked fraction (%)", value=100 * n_masked_imp / n_cells_imp),
                            dict(item="pooled RMSE M1-COMPLETE", value=P_.at["M1", "pooled_rmse"]),
                            dict(item="pooled RMSE M1-IMP", value=P_.at["M1-IMP", "pooled_rmse"]),
                            dict(item="pooled MAE M1-COMPLETE", value=P_.at["M1", "pooled_mae"]),
                            dict(item="pooled MAE M1-IMP", value=P_.at["M1-IMP", "pooled_mae"]),
                            dict(item="pooled R2 M1-COMPLETE", value=P_.at["M1", "pooled_r2"]),
                            dict(item="pooled R2 M1-IMP", value=P_.at["M1-IMP", "pooled_r2"]),
                            dict(item="RMSE difference (IMP - COMPLETE)", value=P_.at["M1-IMP", "pooled_rmse"] - P_.at["M1", "pooled_rmse"]),
                            dict(item="relative RMSE change (%)", value=imp_rel_change),
                            dict(item="max |OOF prediction difference| IMP vs COMPLETE", value=float(np.max(np.abs(oof["M1-IMP"] - oof["M1"])))),
                            dict(item="mean |OOF prediction difference| IMP vs COMPLETE", value=float(np.mean(np.abs(oof["M1-IMP"] - oof["M1"]))))])
imp_summary.to_csv(T / "part8a_imputation_sensitivity.csv", index=False)

oof_out = train[["game_id", "team_id", "team_abbr"]].assign(outer_fold=fold_of_row, est_ortg=y_all, **{f"pred_{m.replace('-', '_')}": p for m, p in oof.items()})
oof_out.to_csv(P / "part8a_oof_predictions.csv", index=False)

# =================================================================== 7. full-training diagnostics and coefficients
full = add_hhi_deviation(train, train)            # full-training team means (diagnostics only; not an OOF quantity)
game_codes = pd.factorize(full.game_id)[0]


def full_training_ols(model):
    num, _, info = numeric_block(model, full, full)
    X = sm.add_constant(pd.concat([num, reference_dummies(full, full)], axis=1))
    fit_plain = sm.OLS(full.est_ortg, X).fit()
    fit_cluster = sm.OLS(full.est_ortg, X).fit(cov_type="cluster", cov_kwds={"groups": game_codes})
    return X, fit_plain, fit_cluster, info


def diagnostics(model):
    X, res, _, _ = full_training_ols(model)
    infl = res.get_influence()
    stud, hat, cooks = infl.resid_studentized_internal, infl.hat_matrix_diag, infl.cooks_distance[0]
    n, p = X.shape
    bp_lm, bp_p, _, _ = het_breuschpagan(res.resid, X)
    pair = full.assign(resid=res.resid.values).sort_values(["game_id", "team_id"]).groupby("game_id").resid.agg(["first", "last"])
    num_cols = [c for c in X.columns if c in CONTEXT_NUM + SHOT or c.startswith("PC")]
    vif = {c: variance_inflation_factor(X.to_numpy(), list(X.columns).index(c)) for c in num_cols}
    form_check = {}
    for c in num_cols:
        if X[c].nunique() <= 20:
            # discrete predictor (counts, rest days): LOWESS breaks down with many tied x values -> mean residual per value (>= 30 rows)
            means = res.resid.groupby(X[c]).agg(["mean", "size"])
            form_check[f"max |mean residual| over values of {c} with >= 30 rows (ORtg points)"] = float(means.loc[means["size"] >= 30, "mean"].abs().max())
        else:
            lo, hi = np.percentile(X[c], [5, 95])
            sm_curve = lowess(res.resid, X[c], frac=0.3, it=3)
            inside = (sm_curve[:, 0] >= lo) & (sm_curve[:, 0] <= hi)
            form_check[f"max |LOWESS of residuals| within 5-95% of {c} (ORtg points)"] = float(np.max(np.abs(sm_curve[inside, 1])))
    rows = [("n observations", n), ("columns incl. intercept", p), ("design rank", int(np.linalg.matrix_rank(X.to_numpy()))),
            ("R2 (in-sample, full training)", res.rsquared), ("adjusted R2", res.rsquared_adj), ("residual SD (sqrt of MSE resid)", np.sqrt(res.mse_resid)),
            ("studentized residual skewness", stats.skew(stud)), ("studentized residual excess kurtosis", stats.kurtosis(stud)),
            ("share |studentized residual| > 3", np.mean(np.abs(stud) > 3)),
            ("Breusch-Pagan LM (information only)", bp_lm), ("Breusch-Pagan p (information only)", bp_p),
            ("residual SD, lowest fitted quintile", res.resid[pd.qcut(res.fittedvalues, 5, labels=False) == 0].std()),
            ("residual SD, highest fitted quintile", res.resid[pd.qcut(res.fittedvalues, 5, labels=False) == 4].std()),
            ("same-game residual correlation (two rows of a game)", pair["first"].corr(pair["last"])),
            ("mean leverage (p/n)", hat.mean()), ("max leverage", hat.max()), ("rows with leverage > 2p/n", int((hat > 2 * p / n).sum())),
            ("max Cook's distance", cooks.max()), ("rows with Cook's distance > 4/n (flag only)", int((cooks > 4 / n).sum()))]
    rows += [(f"VIF {c} (with FE + venue)", v) for c, v in vif.items()]
    rows += list(form_check.items())
    table = pd.DataFrame(rows, columns=["diagnostic", "value"]).assign(model=model)
    top = full.assign(cooks=cooks, leverage=hat, stud=stud, fitted=res.fittedvalues.values)[["game_id", "team_abbr", "opponent_abbr", "est_ortg", "fitted", "stud", "leverage", "cooks"]]
    return table, top.sort_values("cooks", ascending=False).head(5).assign(model=model), (X, res, stud, hat, cooks)


diag_models = ["M1"] + ([best_ols] if best_ols != "M1" else [])
diag_tables, top_infl, diag_store = [], [], {}
for m in diag_models:
    t_, top_, store = diagnostics(m)
    diag_tables.append(t_)
    top_infl.append(top_)
    diag_store[m] = store
pd.concat(diag_tables).to_csv(T / "part8a_ols_diagnostics.csv", index=False)
pd.concat(top_infl).to_csv(T / "part8a_ols_top_influence.csv", index=False)

# OLS coefficients in practical units (M1; M3 components for the PCR interpretation)
UNITS = {"hhi_deviation": (0.01, "+0.01 HHI deviation"), "top1_fga_share": (0.05, "+5 pp top-1 share"), "top2_fga_share": (0.05, "+5 pp top-2 share"),
         "n_shooters": (1, "+1 shooter"), "active_players": (1, "+1 active player"), "three_point_attempt_rate": (0.05, "+5 pp 3PA rate"),
         "rest_days": (1, "+1 rest day"), "opponent_rest_days": (1, "+1 opponent rest day"), "home_away=Home": (1, "Home vs Away"),
         "home_away=Undetermined": (1, "Undetermined vs Away (10 rows)"), "PC1": (1, "+1 PC1 score unit"), "PC2": (1, "+1 PC2 score unit")}
coef_rows = []
for m in ["M0", "M1", "M3"] + ([best_ols] if best_ols not in ["M1", "M3"] else []):
    X, res_plain, res_cl, info = full_training_ols(m)
    ci = res_cl.conf_int()
    for c in [c for c in UNITS if c in X.columns]:
        u, lab = UNITS[c]
        coef_rows.append(dict(model=m, term=c, unit=lab, coef_per_unit=res_cl.params[c] * u, cluster_se_per_unit=res_cl.bse[c] * u,
                              ci_low=ci.loc[c, 0] * u, ci_high=ci.loc[c, 1] * u, conventional_se_per_unit=res_plain.bse[c] * u,
                              coef_per_sd=res_cl.params[c] * X[c].std(ddof=0), sd_of_predictor=X[c].std(ddof=0)))
ols_coefs = pd.DataFrame(coef_rows)
ols_coefs.to_csv(T / "part8a_ols_coefficients.csv", index=False)
r2_in = {m: full_training_ols(m)[1].rsquared for m in ["M0", "M1", "M2", "M3"]}
pd.DataFrame([dict(model=m, in_sample_r2_full_training=r, incremental_r2_vs_M0=r - r2_in["M0"], pooled_oof_r2=P_.at[m, "pooled_r2"],
                   optimism_in_sample_minus_oof=r - P_.at[m, "pooled_r2"]) for m, r in r2_in.items()]).to_csv(T / "part8a_in_sample_vs_oof_r2.csv", index=False)

# Regularized: tune on the full training sample with the same 5 grouped folds (preprocessing refit in every fold), refit on all rows
reg_full_rows, reg_choice_rows = [], []
X1, res1, _, _ = full_training_ols("M1")
ols_std = {c: res1.params[c] * X1[c].std(ddof=0) for c in CONTEXT_NUM + SHOT}
for model in REG_MODELS:
    grid = [(a, l) for l in GRIDS[model]["l1_ratio"] for a in GRIDS[model]["alpha"]]
    pred = {g: np.full(len(train), np.nan) for g in grid}
    for fit_idx, val_idx in outer_splits:
        X_f, X_v, y_f, *_ = regularized_design(train.iloc[fit_idx], train.iloc[val_idx])
        for a, l in grid:
            pred[(a, l)][val_idx] = fit_regularized(model, a, l, X_f, y_f)[0].predict(X_v)
    curve = pd.DataFrame([dict(alpha=a, l1_ratio=l, cv_rmse=rmse(y_all, pred[(a, l)])) for a, l in grid])
    best = curve[curve.cv_rmse <= curve.cv_rmse.min() + 1e-9].sort_values(["alpha", "l1_ratio"], ascending=False, na_position="last").iloc[0]
    l1 = None if pd.isna(best.l1_ratio) else float(best.l1_ratio)
    X_f, _, y_f, cols, scaler, _ = regularized_design(train, train)
    est, warn = fit_regularized(model, float(best.alpha), l1, X_f, y_f)
    coefs = pd.Series(est.coef_, index=cols)
    reg_choice_rows.append(dict(model=model, alpha=float(best.alpha), l1_ratio=l1, cv_rmse=float(best.cv_rmse),
                                at_grid_boundary=bool(np.isclose(best.alpha, min(GRIDS[model]["alpha"])) or np.isclose(best.alpha, max(GRIDS[model]["alpha"]))),
                                n_columns=len(cols), n_zero=int((coefs.abs() <= 1e-12).sum()),
                                n_zero_team=int((coefs[[c for c in cols if c.startswith("team_id=")]].abs() <= 1e-12).sum()),
                                n_zero_opponent=int((coefs[[c for c in cols if c.startswith("opponent_id=")]].abs() <= 1e-12).sum()),
                                n_zero_numeric=int((coefs[CONTEXT_NUM + SHOT].abs() <= 1e-12).sum()),
                                l2_numeric_std_ratio_to_ols=float(np.linalg.norm(coefs[CONTEXT_NUM + SHOT]) / np.linalg.norm(list(ols_std.values()))),
                                convergence_warnings=warn))
    sd = pd.Series(scaler.scale_, index=cols)
    for c in CONTEXT_NUM + SHOT + ["home_away=Home", "home_away=Away", "home_away=Undetermined"]:
        if c in cols:
            u = UNITS.get(c, (1, "+1 indicator"))[0]
            reg_full_rows.append(dict(model=model, term=c, coef_standardized=coefs[c], coef_original_per_unit=coefs[c] / sd[c] * u,
                                      unit=UNITS.get(c, (1, "indicator = 1"))[1], ols_m1_standardized=ols_std.get(c, np.nan), is_zero=bool(abs(coefs[c]) <= 1e-12)))
reg_choice = pd.DataFrame(reg_choice_rows)
reg_choice.to_csv(T / "part8a_regularized_full_training.csv", index=False)
reg_coefs = pd.DataFrame(reg_full_rows)
reg_coefs.to_csv(T / "part8a_regularized_coefficients.csv", index=False)

# sanity: sklearn OLS on full training reproduces statsmodels fitted values
sk_full, _ = ols_fit_predict("M1", train, train)
record_check("sklearn and statsmodels M1 full-training fits agree", bool(np.allclose(sk_full, res1.fittedvalues.values, atol=1e-8)))

# =================================================================== 8. figures
plt.rcParams.update({"font.size": 9, "axes.titlesize": 10, "axes.labelsize": 9})
C_OLS, C_REG, C_BASE = "#0e7c86", "#5b3f86", "#7a8794"
order = ["M0", "M1", "M2", "M3", "M4", "M5", "M6"]
colors = [C_BASE] + [C_OLS] * 3 + [C_REG] * 3


def save(fig, name):
    fig.savefig(F / f"{name}.png", dpi=300, bbox_inches="tight")
    fig.savefig(F / f"{name}.pdf", bbox_inches="tight")
    plt.close(fig)


fig, ax = plt.subplots(1, 2, figsize=(12, 4.6), gridspec_kw={"width_ratios": [1, 1.25], "wspace": 0.55})
ypos = np.arange(len(order))[::-1]
ax[0].barh(ypos, [P_.at[m, "pooled_rmse"] for m in order], color=colors, alpha=0.85)
for y, m in zip(ypos, order):
    fr = fold_metrics[fold_metrics.model == m].rmse
    ax[0].scatter(fr, np.full(len(fr), y), s=10, color="black", zorder=3)
    ax[0].text(0.3, y, f"{P_.at[m, 'pooled_rmse']:.3f}", va="center", fontsize=8, color="white", fontweight="bold")
ax[0].set_yticks(ypos, [MODEL_NAME[m] for m in order])
ax[0].set_xlim(0, max(fold_metrics.rmse) * 1.12)
ax[0].set_xlabel("RMSE (ORtg points per 100 possessions)")
ax[0].set_title("(a) Pooled out-of-fold RMSE (bars) and 5 fold RMSEs (dots)")
for y, m in zip(ypos[1:], order[1:]):
    d = fold_metrics[fold_metrics.model == "M0"].rmse.to_numpy() - fold_metrics[fold_metrics.model == m].rmse.to_numpy()
    ax[1].scatter(d, np.full(len(d), y), s=14, color="black", zorder=3, label="fold-level difference" if m == "M1" else None)
    pooled_d = P_.at["M0", "pooled_rmse"] - P_.at[m, "pooled_rmse"]
    ax[1].scatter([pooled_d], [y], marker="D", s=40, color=colors[order.index(m)], zorder=4, label="pooled OOF difference" if m == "M1" else None)
ax[1].axvspan(-PRACTICAL_RMSE, PRACTICAL_RMSE, color="#f3e3bf", alpha=0.6, label=f"±{PRACTICAL_RMSE:.2f} practical threshold")
ax[1].axvline(0, color="black", lw=0.8)
ax[1].set_yticks(ypos[1:], [MODEL_NAME[m] for m in order[1:]])
ax[1].set_xlabel("RMSE(M0) − RMSE(model), ORtg points (positive = better than M0)")
ax[1].set_title("(b) Paired differences from the context-only baseline")
ax[1].legend(fontsize=7, loc="upper center", bbox_to_anchor=(0.5, -0.16), ncol=3, frameon=False)
fig.text(0.01, -0.12, "Training sample, 1,942 team-games, 5-fold GroupKFold by game. Dots show fold-to-fold variability, not confidence intervals.", fontsize=7.5)
save(fig, "fig15_model_comparison")

p_best = oof[best_all]
fig, ax = plt.subplots(1, 2, figsize=(10, 4.2))
ax[0].scatter(p_best, y_all, s=5, alpha=0.35, color=C_OLS)
lims = [min(y_all.min(), p_best.min()) - 2, max(y_all.max(), p_best.max()) + 2]
ax[0].plot(lims, lims, color="black", lw=0.9, label="perfect prediction (y = ŷ)")
ax[0].set_xlim(lims), ax[0].set_ylim(lims)
ax[0].set_xlabel("Out-of-fold predicted est. ORtg"), ax[0].set_ylabel("Observed est. ORtg")
ax[0].set_title(f"(a) {MODEL_NAME[best_all]}: observed vs out-of-fold prediction")
ax[0].legend(fontsize=7)
res_best = y_all - p_best
lw = lowess(res_best, p_best, frac=0.3, it=3)
ax[1].scatter(p_best, res_best, s=5, alpha=0.35, color=C_OLS)
ax[1].plot(lw[:, 0], lw[:, 1], color="#b7791f", lw=2, label="LOWESS")
ax[1].axhline(0, color="black", lw=0.8)
ax[1].set_xlabel("Out-of-fold predicted est. ORtg"), ax[1].set_ylabel("Observed − predicted (ORtg points)")
ax[1].set_title("(b) Out-of-fold residuals")
ax[1].legend(fontsize=7)
save(fig, "fig16_oof_observed_vs_predicted")

X, res, stud, hat, cooks = diag_store["M1"]
fig, ax = plt.subplots(2, 3, figsize=(12, 7))
lw = lowess(res.resid, res.fittedvalues, frac=0.3, it=3)
ax[0, 0].scatter(res.fittedvalues, res.resid, s=4, alpha=0.35, color=C_OLS)
ax[0, 0].plot(lw[:, 0], lw[:, 1], color="#b7791f", lw=2), ax[0, 0].axhline(0, color="black", lw=0.8)
ax[0, 0].set(xlabel="Fitted est. ORtg", ylabel="Residual (ORtg points)", title="(a) Residuals vs fitted")
stats.probplot(stud, dist="norm", plot=ax[0, 1])
ax[0, 1].get_lines()[0].set(markersize=2, alpha=0.5, color=C_OLS)
ax[0, 1].set(title="(b) Normal Q–Q of studentized residuals", xlabel="Theoretical quantiles", ylabel="Studentized residuals")
ax[0, 2].hist(res.resid, bins=45, density=True, color=C_OLS, alpha=0.7)
xs = np.linspace(res.resid.min(), res.resid.max(), 200)
ax[0, 2].plot(xs, stats.norm.pdf(xs, 0, res.resid.std()), color="black", lw=1, label="normal with same SD")
ax[0, 2].set(title="(c) Residual distribution", xlabel="Residual (ORtg points)", ylabel="Density")
ax[0, 2].legend(fontsize=7)
ax[1, 0].scatter(hat, stud, s=6 + 400 * cooks, alpha=0.4, color=C_OLS)
ax[1, 0].axvline(2 * X.shape[1] / len(full), color="grey", ls="--", lw=0.8, label="2p/n")
ax[1, 0].set(title="(d) Leverage vs studentized residual (size = Cook's D)", xlabel="Leverage (hat value)", ylabel="Studentized residual")
ax[1, 0].legend(fontsize=7)
lw = lowess(res.resid, X["hhi_deviation"], frac=0.3, it=3)
ax[1, 1].scatter(X["hhi_deviation"], res.resid, s=4, alpha=0.35, color=C_OLS)
ax[1, 1].plot(lw[:, 0], lw[:, 1], color="#b7791f", lw=2, label="LOWESS"), ax[1, 1].axhline(0, color="black", lw=0.8)
ax[1, 1].set(xlabel="HHI deviation (training-mean centred)", ylabel="Residual (ORtg points)", title="(e) Residuals vs HHI deviation (functional form)")
ax[1, 1].legend(fontsize=7)
jitter = np.random.default_rng(OUTER_SEED).uniform(-0.2, 0.2, len(X))          # display only
means = res.resid.groupby(X["n_shooters"]).agg(["mean", "size"])
means = means[means["size"] >= 30]
ax[1, 2].scatter(X["n_shooters"] + jitter, res.resid, s=4, alpha=0.3, color=C_OLS)
ax[1, 2].plot(means.index, means["mean"], color="#b7791f", marker="o", lw=2, label="mean residual (values with ≥ 30 rows)")
ax[1, 2].axhline(0, color="black", lw=0.8)
ax[1, 2].set(xlabel="N shooters (jittered for display)", ylabel="Residual (ORtg points)", title="(f) Residuals vs N shooters (functional form)")
ax[1, 2].legend(fontsize=7)
fig.suptitle("M1 full OLS, full-training fit (n = 1,942): diagnostics are separate from the out-of-fold evaluation", fontsize=10)
fig.tight_layout()
save(fig, "fig17_ols_diagnostics")

curves = pd.read_csv(T / "part8a_inner_cv_curves.csv")
fig, ax = plt.subplots(2, 2, figsize=(11, 8))
terms = CONTEXT_NUM + SHOT
yp = np.arange(len(terms))[::-1]
for j, (lab, vals, mk, col) in enumerate([("OLS (M1)", [ols_std[t] for t in terms], "o", C_OLS)]
                                         + [(MODEL_NAME[m], [reg_coefs[(reg_coefs.model == m) & (reg_coefs.term == t)].coef_standardized.iloc[0] for t in terms], s_, c_)
                                            for m, s_, c_ in [("M4", "s", "#5b3f86"), ("M5", "^", "#b7791f"), ("M6", "v", "#a8553d")]]):
    ax[0, 0].scatter(vals, yp + 0.18 - 0.12 * j, marker=mk, color=col, s=22, label=lab)
ax[0, 0].axvline(0, color="black", lw=0.8)
ax[0, 0].set_yticks(yp, [LABEL[t] for t in terms])
ax[0, 0].set(xlabel="Coefficient per 1 SD of predictor (ORtg points)", title="(a) Standardized coefficients, full-training fits")
ax[0, 0].legend(fontsize=7)
for a_, m in [(ax[0, 1], "M4"), (ax[1, 0], "M5")]:
    for k in range(1, N_OUTER + 1):
        c_ = curves[(curves.model == m) & (curves.outer_fold == k)]
        a_.plot(np.log10(c_.alpha), c_.inner_rmse, marker=".", lw=1, label=f"outer fold {k}")
        chosen = tuning[(tuning.model == m) & (tuning.outer_fold == k)].alpha.iloc[0]
        a_.axvline(np.log10(chosen), color="grey", lw=0.5, ls=":")
    a_.set(xlabel="log10(alpha)", ylabel="Inner-CV RMSE (pooled over 3 inner folds)", title=f"({'b' if m == 'M4' else 'c'}) {MODEL_NAME[m]}: inner tuning curves")
    a_.legend(fontsize=6)
for l1, col in zip([0.1, 0.5, 0.9], ["#0e7c86", "#5b3f86", "#b7791f"]):
    c_ = curves[(curves.model == "M6") & np.isclose(curves.l1_ratio, l1)].groupby("alpha").inner_rmse.mean()
    ax[1, 1].plot(np.log10(c_.index), c_.values, marker=".", color=col, label=f"l1_ratio = {l1}")
ax[1, 1].set(xlabel="log10(alpha)", ylabel="Mean inner-CV RMSE over outer folds", title="(d) M6 Elastic Net: inner tuning curves")
ax[1, 1].legend(fontsize=7)
fig.text(0.01, -0.01, "Ridge alpha is on sklearn's sum-of-squares scale; Lasso/Elastic Net alpha on the (1/2n) scale - the x-axes are not comparable across panels.", fontsize=7.5)
fig.tight_layout()
save(fig, "fig18_coefficients_tuning")

# =================================================================== Part 8B proposal (NOT executed) + checks
proposal = pd.DataFrame([
    ("models carried forward", f"all seven M0-M6, each evaluated once (course section G: all features / feature selection / dimension reduction / Ridge / Lasso / Elastic Net). Roles fixed now from CV: M0 = RQ2 baseline, M1 = RQ2 model, best OLS representation = {best_ols} (pooled OOF RMSE; M1-M3 practically tied), provisional best overall = {best_all}. No choice is made or changed on the test set"),
    ("primary comparison", "Delta RMSE = RMSE_test(M0) - RMSE_test(M1) on the 486 test team-games; plus relative change, MAE and R2 differences"),
    ("final features", "context block (team, opponent, venue incl. Undetermined, rest days, opponent rest days, 3PA rate, active players) + shot block (HHI deviation, top-1, top-2, n shooters); M2 filter / M3 PCA refit on all 1942 training rows"),
    ("HHI deviation for test rows", "test HHI minus the team mean HHI of the 1942 training rows (never test means)"),
    ("final tuning", "alpha (and l1_ratio) chosen by 5-fold GroupKFold on the full training data with the same outer folds and grids (fold-internal preprocessing) - already computed in tables/part8a_regularized_full_training.csv; then refit on all 1942 rows"),
    ("final preprocessing", "OLS: reference coding learned on training; regularized: full one-hot + StandardScaler learned on training; unseen category -> zeros"),
    ("metrics", "RMSE (primary), MAE, R2 = 1 - SSE/SST with SST around the training mean of est_ortg (reported also with the test mean)"),
    ("test-set restrictions", "test opened once after Enes approves this specification; no re-tuning, re-selection or model changes after viewing test results; any later analysis is labelled post hoc"),
    ("not carried forward", "M1-IMP (sensitivity only), t-SNE (visualization only)"),
], columns=["item", "proposal"])
proposal.to_csv(T / "part8b_proposed_spec.csv", index=False)

record_check("all regularized fits converged (no ConvergenceWarning, outer + inner)", int(tuning.convergence_warnings_inner.sum() + tuning.convergence_warnings_outer.sum()) == 0,
             f"inner {int(tuning.convergence_warnings_inner.sum())}, outer {int(tuning.convergence_warnings_outer.sum())}")
record_check("final selected alphas not on a grid boundary (after pre-specified rule)", not bool((tuning.at_lower_bound | (tuning.at_upper_bound & (tuning.n_nonzero > 0))).any()),
             f"grid extensions: {len(grid_events)}")
record_check("M1 and M0 differ only in the 4 shot columns", [b - a for a, b in zip(n_predictors["M0"], n_predictors["M1"])] == [4] * N_OUTER)
record_check("pooled R2 computed from pooled OOF predictions (recomputed independently)",
             abs(perf.set_index("model").at["M1", "pooled_r2"] - (1 - np.sum((y_all - oof["M1"]) ** 2) / np.sum((y_all - y_all.mean()) ** 2))) < 1e-12)
record_check("M1-IMP masked cells = sum of the 6 variables' Part 4 counts (563)", n_masked_imp == 563, f"{n_masked_imp} / {n_cells_imp}")
record_check("every masked fitting cell is used in exactly one outer fitting set per fold rule (each cell masked in 4 of 5 folds)",
             int(imp_folds.masked_cells_fit.sum()) == 4 * n_masked_imp, int(imp_folds.masked_cells_fit.sum()))
record_check("M3 retained component count recorded for every fold", len(m3_rows) == N_OUTER, [r["k_retained"] for r in m3_rows])
record_check("M2 selected set recorded for every fold", len(m2_rows) == N_OUTER, [r["selected"] for r in m2_rows])
record_check("design rank = number of columns in full-training diagnostics", all(
    int(t_.set_index("diagnostic").at["design rank", "value"]) == int(t_.set_index("diagnostic").at["columns incl. intercept", "value"]) for t_ in diag_tables))
record_check("re-running the outer split gives identical folds (seed 411)", all(
    (a[1] == b[1]).all() for a, b in zip(outer_splits, GroupKFold(n_splits=N_OUTER, shuffle=True, random_state=OUTER_SEED).split(train, groups=train.game_id))))
chk = pd.DataFrame(checks)
chk.to_csv(T / "part8a_checks.csv", index=False)

print(perf[["model", "pooled_rmse", "pooled_mae", "pooled_r2", "fold_rmse_sd", "predictors_by_fold", "hyperparameters"]].to_string(index=False))
print(comparisons[["comparison", "delta_rmse_base_minus_alt", "relative_rmse_improvement_pct", "folds_alt_better", "prespecified_category"]].to_string(index=False))
print("best OLS:", best_ols, "best overall:", best_all, "grid events:", grid_events)
print(chk.status.value_counts().to_dict())
print(chk[chk.status != "PASS"].to_string(index=False))
