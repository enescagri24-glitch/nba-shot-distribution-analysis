"""Step 16 (Part 4) - Fair comparison of Median, KNN and Iterative imputation on the artificially masked TRAINING data.

AI-assisted code (Claude Code, Anthropic), written under the author's direction - see the repository README (AI use and contributions).

Input : data/processed/analysis_train_mcar5.csv      (training rows, ~5 % cells blank)
        data/processed/mcar_mask_train_seed411.csv   (masked positions + original values; used ONLY to score reconstructions)
        data/processed/analysis_dataset.csv          (training rows only, for the complete original variables)
        data/processed/split_assignment.csv
Output: tables/imputation_performance.csv            per variable x method: MAE, RMSE, standardized RMSE, mean difference, SD / median / IQR at masked cells
        tables/imputation_performance_summary.csv    per method: mean standardized RMSE (average of STANDARDIZED values only), MAE-free
        tables/imputation_distribution_comparison.csv full-variable distributions: original / masked-observed / 3 methods
        tables/imputation_bound_checks.csv           mathematical-limit checks on imputed rows (violations are reported, never corrected)
        tables/imputation_replicates.csv             5 extra independent masks (seeds 412-416) as a robustness check
        tables/imputation_settings.csv               methods, parameters, folds
        figures/figM2_distribution_comparison.(png|pdf), figures/figM3_imputation_performance.(png|pdf)

Protocol: 5-fold GroupKFold by game_id on the 1942 training rows. For every fold the scaler and the imputer are fit on the training part
of the fold only and applied to the validation part; the true values of masked validation cells are used only for scoring.
The dependent variable and every non-selected column are never given to an imputer. The test set is not read.
"""
import warnings
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import ks_2samp
from sklearn.exceptions import ConvergenceWarning
from sklearn.impute import IterativeImputer, KNNImputer
from sklearn.linear_model import BayesianRidge
from sklearn.model_selection import GroupKFold
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parent.parent
SEED = 411
N_FOLDS = 5
VARS = ["hhi", "top1_fga_share", "top2_fga_share", "n_shooters", "active_players", "three_point_attempt_rate", "assist_per_fga", "offensive_rebound_rate"]
METHODS = ["median", "knn", "iterative"]
LABEL = {"median": "Median", "knn": "KNN (k=5)", "iterative": "Iterative (BayesianRidge)"}
KNN_K, ITER_MAX = 5, 10

split = pd.read_csv(ROOT / "data/processed/split_assignment.csv", dtype={"game_id": str})
train_keys = split[split.split == "train"][["game_id", "team_id"]]
original = pd.read_csv(ROOT / "data/processed/analysis_dataset.csv", dtype={"game_id": str}).merge(train_keys, on=["game_id", "team_id"])
masked_file = pd.read_csv(ROOT / "data/processed/analysis_train_mcar5.csv", dtype={"game_id": str})
original = original.set_index(["game_id", "team_id"]).loc[list(zip(masked_file.game_id, masked_file.team_id))].reset_index()
assert len(original) == len(masked_file) == 1942 and (original.game_id.values == masked_file.game_id.values).all()
groups = masked_file.game_id.values
TRUTH = original[VARS].to_numpy(float)
SD_TRUTH = TRUTH.std(axis=0, ddof=1)       # SD of the complete original training variable (scale for standardized RMSE)


def make_imputer(method):
    if method == "median":
        return None
    if method == "knn":
        return KNNImputer(n_neighbors=KNN_K, weights="uniform", metric="nan_euclidean")
    return IterativeImputer(estimator=BayesianRidge(), max_iter=ITER_MAX, tol=1e-3, initial_strategy="median", imputation_order="ascending",
                            sample_posterior=False, random_state=SEED)


def impute_fold(method, X_fit, X_apply):
    """Fit scaler + imputer on X_fit only, transform X_apply. NaNs are allowed in both."""
    if method == "median":
        medians = np.nanmedian(X_fit, axis=0)
        return np.where(np.isnan(X_apply), medians, X_apply)
    scaler = StandardScaler().fit(X_fit)                 # ignores NaN when fitting
    imputer = make_imputer(method).fit(scaler.transform(X_fit))
    return scaler.inverse_transform(imputer.transform(scaler.transform(X_apply)))


def run(X_masked, mask):
    """5-fold GroupKFold; returns {method: out-of-fold completed matrix} and convergence warnings."""
    kwargs = {"n_splits": N_FOLDS}
    folds = list(GroupKFold(**kwargs).split(X_masked, groups=groups))
    completed = {m: X_masked.copy() for m in METHODS}
    conv = {m: 0 for m in METHODS}
    for tr, va in folds:
        for m in METHODS:
            with warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter("always")
                out = impute_fold(m, X_masked[tr], X_masked[va])
            conv[m] += sum(issubclass(w.category, ConvergenceWarning) for w in caught)
            completed[m][va] = out
    return completed, conv, folds


def score(completed, mask, truth=TRUTH):
    rows = []
    for m in METHODS:
        for j, v in enumerate(VARS):
            idx = mask[:, j]
            est, true = completed[m][idx, j], truth[idx, j]
            err = est - true
            rmse = float(np.sqrt(np.mean(err ** 2)))
            rows.append(dict(variable=v, method=m, n_masked_cells=int(idx.sum()), MAE=float(np.mean(np.abs(err))), RMSE=rmse, standardized_RMSE=rmse / SD_TRUTH[j],
                             mean_difference=float(np.mean(err)), true_mean=float(true.mean()), imputed_mean=float(est.mean()),
                             true_sd=float(true.std(ddof=1)), imputed_sd=float(est.std(ddof=1)), sd_ratio=float(est.std(ddof=1) / true.std(ddof=1)),
                             true_median=float(np.median(true)), imputed_median=float(np.median(est)),
                             true_iqr=float(np.subtract(*np.percentile(true, [75, 25]))), imputed_iqr=float(np.subtract(*np.percentile(est, [75, 25])))))
    return pd.DataFrame(rows)


# ---------------------------------------------------------------- primary experiment (seed 411 mask from step 15)
X_masked = masked_file[VARS].to_numpy(float)
mask_primary = np.isnan(X_masked)
assert mask_primary.sum() == 777 and not np.isnan(TRUTH).any()
completed, conv, folds = run(X_masked, mask_primary)
perf = score(completed, mask_primary)
perf.to_csv(ROOT / "tables/imputation_performance.csv", index=False)

summary = perf.groupby("method").agg(mean_standardized_RMSE=("standardized_RMSE", "mean"), max_standardized_RMSE=("standardized_RMSE", "max"),
                                     mean_abs_mean_difference_in_SD_units=("mean_difference", lambda s: 0), mean_sd_ratio=("sd_ratio", "mean")).reset_index()
std_bias = perf.assign(bias_sd=perf.mean_difference.abs() / np.array([SD_TRUTH[VARS.index(v)] for v in perf.variable]))
summary["mean_abs_bias_in_SD_units"] = summary.method.map(std_bias.groupby("method").bias_sd.mean())
summary = summary.drop(columns="mean_abs_mean_difference_in_SD_units")
summary["n_variables_best_by_standardized_RMSE"] = summary.method.map(
    perf.loc[perf.groupby("variable").standardized_RMSE.idxmin()].method.value_counts()).fillna(0).astype(int)
summary["iterative_convergence_warnings"] = summary.method.map(conv)
summary.to_csv(ROOT / "tables/imputation_performance_summary.csv", index=False)

# ---------------------------------------------------------------- full distribution comparison
dist_rows = []
for j, v in enumerate(VARS):
    sets = {"original": TRUTH[:, j], "masked_observed_only": X_masked[~mask_primary[:, j], j]}
    sets.update({m: completed[m][:, j] for m in METHODS})
    ref = sets["original"]
    for name, x in sets.items():
        q1, q3 = np.percentile(x, [25, 75])
        dist_rows.append(dict(variable=v, dataset=name, n=len(x), mean=x.mean(), sd=x.std(ddof=1), sd_change_vs_original=x.std(ddof=1) - ref.std(ddof=1),
                              median=np.median(x), q1=q1, q3=q3, iqr=q3 - q1, skewness=float(pd.Series(x).skew()),
                              ks_distance_vs_original=float(ks_2samp(x, ref, method="asymp").statistic)))
pd.DataFrame(dist_rows).to_csv(ROOT / "tables/imputation_distribution_comparison.csv", index=False)

# ---------------------------------------------------------------- mathematical limits on imputed rows (reported, NOT corrected)
idx = {v: i for i, v in enumerate(VARS)}
ANY = lambda *vs: mask_primary[:, [idx[v] for v in vs]].any(axis=1)
bound_rows = []
for m in METHODS:
    C = completed[m]
    col = lambda v: C[:, idx[v]]
    eps = 1e-9
    tests = [
        ("hhi in (0, 1]", ANY("hhi"), (col("hhi") <= 0) | (col("hhi") > 1)),
        ("top1_fga_share in (0, 1]", ANY("top1_fga_share"), (col("top1_fga_share") <= 0) | (col("top1_fga_share") > 1)),
        ("top2_fga_share in (0, 1]", ANY("top2_fga_share"), (col("top2_fga_share") <= 0) | (col("top2_fga_share") > 1)),
        ("three_point_attempt_rate in [0, 1]", ANY("three_point_attempt_rate"), (col("three_point_attempt_rate") < 0) | (col("three_point_attempt_rate") > 1)),
        ("offensive_rebound_rate in [0, 1]", ANY("offensive_rebound_rate"), (col("offensive_rebound_rate") < 0) | (col("offensive_rebound_rate") > 1)),
        ("assist_per_fga >= 0", ANY("assist_per_fga"), col("assist_per_fga") < 0),
        ("n_shooters >= 1", ANY("n_shooters"), col("n_shooters") < 1),
        ("active_players >= 1", ANY("active_players"), col("active_players") < 1),
        ("n_shooters is an integer (imputed cells)", mask_primary[:, idx["n_shooters"]], np.abs(col("n_shooters") - np.round(col("n_shooters"))) > 1e-6),
        ("active_players is an integer (imputed cells)", mask_primary[:, idx["active_players"]], np.abs(col("active_players") - np.round(col("active_players"))) > 1e-6),
        ("top1 <= top2", ANY("top1_fga_share", "top2_fga_share"), col("top1_fga_share") > col("top2_fga_share") + eps),
        ("top2 <= 2 * top1", ANY("top1_fga_share", "top2_fga_share"), col("top2_fga_share") > 2 * col("top1_fga_share") + eps),
        ("n_shooters <= active_players", ANY("n_shooters", "active_players"), col("n_shooters") > col("active_players") + eps),
        ("hhi >= 1 / n_shooters", ANY("hhi", "n_shooters"), col("hhi") < 1 / np.maximum(col("n_shooters"), 1e-9) - eps),
        ("hhi <= top1 (sum of squared shares <= max share)", ANY("hhi", "top1_fga_share"), col("hhi") > col("top1_fga_share") + eps),
        ("hhi >= top1^2", ANY("hhi", "top1_fga_share"), col("hhi") < col("top1_fga_share") ** 2 - eps),
    ]
    for name, applies, bad in tests:
        bound_rows.append(dict(method=m, constraint=name, n_rows_checked=int(applies.sum()), n_violations=int((applies & bad).sum())))
bounds = pd.DataFrame(bound_rows)
bounds["pct_violations"] = 100 * bounds.n_violations / bounds.n_rows_checked.replace(0, np.nan)
bounds.to_csv(ROOT / "tables/imputation_bound_checks.csv", index=False)

# ---------------------------------------------------------------- settings
pd.DataFrame([
    ("cross-validation", f"GroupKFold(n_splits={N_FOLDS}) grouped by game_id (both team rows of a game always in the same fold); training rows only (1942)"),
    ("features given to every imputer", ", ".join(VARS) + " (the same 8 variables for all methods); no dependent variable, no identifiers, no categorical, no test rows"),
    ("median", "column medians of the training part of the fold (observed cells only)"),
    ("knn", f"StandardScaler (fit on training part of the fold, NaN ignored) -> KNNImputer(n_neighbors={KNN_K}, weights='uniform', metric='nan_euclidean') -> inverse scaling; scaling is needed because nan_euclidean distance is dominated by large-scale variables otherwise"),
    ("iterative", f"StandardScaler -> IterativeImputer(estimator=BayesianRidge(), max_iter={ITER_MAX}, tol=1e-3, initial_strategy='median', imputation_order='ascending', sample_posterior=False, random_state={SEED}) -> inverse scaling; no min/max clipping"),
    ("evaluation cells", "only the artificially masked cells of the validation part of each fold; every masked cell is scored exactly once (out-of-fold)"),
    ("standardized RMSE", "RMSE divided by the SD of the complete original training variable (ddof=1); only standardized values are averaged across variables"),
    ("invalid predictions", "reported in imputation_bound_checks.csv, never corrected or clipped"),
    ("hyper-parameters", "no search: k=5 and BayesianRidge/10 iterations are conventional defaults chosen before looking at results"),
    ("replicates", "seeds 412-416: independent masks of the same size (777 cells) with the identical protocol; seed 411 is the primary mask"),
], columns=["item", "setting"]).to_csv(ROOT / "tables/imputation_settings.csv", index=False)

# ---------------------------------------------------------------- replicates (robustness only)
rep_rows = []
for seed in range(412, 417):
    rng = np.random.RandomState(seed)
    flat = rng.choice(TRUTH.size, size=777, replace=False)
    mk = np.zeros(TRUTH.size, dtype=bool)
    mk[flat] = True
    mk = mk.reshape(TRUTH.shape)
    Xm = np.where(mk, np.nan, TRUTH)
    comp, _, _ = run(Xm, mk)
    p = score(comp, mk)
    for m in METHODS:
        sub = p[p.method == m]
        rep_rows.append(dict(seed=seed, method=m, mean_standardized_RMSE=sub.standardized_RMSE.mean(), mean_sd_ratio=sub.sd_ratio.mean(),
                             **{f"sRMSE_{r.variable}": r.standardized_RMSE for r in sub.itertuples()}))
reps = pd.DataFrame(rep_rows)
reps.to_csv(ROOT / "tables/imputation_replicates.csv", index=False)

# ---------------------------------------------------------------- figures
plt.rcParams.update({"figure.facecolor": "white", "axes.facecolor": "white", "savefig.facecolor": "white", "font.family": "DejaVu Sans", "font.size": 9,
                     "axes.titlesize": 9.5, "axes.labelsize": 9, "xtick.labelsize": 8, "ytick.labelsize": 8, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.edgecolor": "#6E6E6E", "axes.linewidth": 0.8, "axes.grid": True, "grid.color": "#EDEDED", "grid.linewidth": 0.6, "axes.axisbelow": True})
COLORS = {"original": "#1B3A57", "masked_observed_only": "#8A99A6", "median": "#C98A1B", "knn": "#0E7C86", "iterative": "#8C4F9E"}
STYLE = {"original": "-", "masked_observed_only": "--", "median": "-.", "knn": "-", "iterative": ":"}
NAMES = {"original": "Original (complete)", "masked_observed_only": "After MCAR (observed only)", "median": "Median", "knn": "KNN", "iterative": "Iterative"}
PRETTY = {"hhi": "HHI", "top1_fga_share": "top-1 share", "top2_fga_share": "top-2 share", "n_shooters": "n shooters", "active_players": "active players",
          "three_point_attempt_rate": "3PA rate", "assist_per_fga": "AST / FGA", "offensive_rebound_rate": "OREB rate"}


def kde(x, grid):
    h = 0.9 * min(x.std(ddof=1), (np.percentile(x, 75) - np.percentile(x, 25)) / 1.34) * len(x) ** -0.2
    return np.exp(-0.5 * ((grid[:, None] - x[None, :]) / h) ** 2).sum(axis=1) / (len(x) * h * np.sqrt(2 * np.pi))


fig, axes = plt.subplots(2, 4, figsize=(7.2, 4.9))
fig.subplots_adjust(hspace=0.5, wspace=0.5, bottom=0.17, top=0.93)
for ax, (j, v) in zip(axes.flat, enumerate(VARS)):
    sets = {"original": TRUTH[:, j], "masked_observed_only": X_masked[~mask_primary[:, j], j]}
    sets.update({m: completed[m][:, j] for m in METHODS})
    discrete = v in ("n_shooters", "active_players")
    if discrete:
        levels = np.arange(int(TRUTH[:, j].min()), int(TRUTH[:, j].max()) + 1)
        for name, x in sets.items():
            ax.plot(levels, [np.mean(np.abs(x - l) < 0.5) for l in levels], STYLE[name], color=COLORS[name], linewidth=1.3)
        ax.set_ylabel("Proportion")
    else:
        grid = np.linspace(TRUTH[:, j].min(), TRUTH[:, j].max(), 250)
        for name, x in sets.items():
            ax.plot(grid, kde(x, grid), STYLE[name], color=COLORS[name], linewidth=1.3)
        ax.set_ylabel("Density")
    ax.set_title(PRETTY[v], fontsize=8, fontweight="bold", loc="left")
    ax.tick_params(labelsize=7)
handles = [plt.Line2D([], [], color=COLORS[k], linestyle=STYLE[k], linewidth=1.5, label=NAMES[k]) for k in COLORS]
fig.legend(handles=handles, loc="lower center", bbox_to_anchor=(0.5, 0.03), ncol=5, fontsize=7.5, frameon=False)
fig.text(0.01, 0.003, "Training team-games (n = 1,942). Imputed values are out-of-fold (5-fold GroupKFold by game).", fontsize=7, color="#6E6E6E")
fig.savefig(ROOT / "figures/figM2_distribution_comparison.png", dpi=300)
fig.savefig(ROOT / "figures/figM2_distribution_comparison.pdf")
plt.close(fig)

fig, axes = plt.subplots(1, 2, figsize=(7.2, 4.3))
fig.subplots_adjust(wspace=0.28, bottom=0.27, top=0.9, left=0.09, right=0.99)
labels = [PRETTY[v] for v in VARS] + ["mean of 8"]
x = np.arange(len(labels))
w = 0.26
for k, m in enumerate(METHODS):
    vals = [perf[(perf.method == m) & (perf.variable == v)].standardized_RMSE.iloc[0] for v in VARS]
    vals.append(float(np.mean(vals)))
    axes[0].bar(x + (k - 1) * w, vals, w, color=COLORS[m], label=LABEL[m], alpha=0.9)
axes[0].set_xticks(x)
axes[0].set_xticklabels(labels, rotation=55, ha="right", fontsize=7)
axes[0].set_ylabel("Standardized RMSE")
axes[0].set_ylim(0, 1.45)
axes[0].set_title("(a) Accuracy (lower = better)", loc="left", fontweight="bold")
axes[0].legend(fontsize=7, frameon=False, loc="upper left", ncol=3, columnspacing=0.8, handlelength=1.2)
for k, m in enumerate(METHODS):
    vals = [perf[(perf.method == m) & (perf.variable == v)].sd_ratio.iloc[0] for v in VARS]
    axes[1].bar(np.arange(len(VARS)) + (k - 1) * w, vals, w, color=COLORS[m], alpha=0.9)
axes[1].axhline(1, color="#1B3A57", linestyle="--", linewidth=1)
axes[1].set_xticks(np.arange(len(VARS)))
axes[1].set_xticklabels([PRETTY[v] for v in VARS], rotation=55, ha="right", fontsize=7)
axes[1].set_ylabel("SD(imputed) / SD(true)")
axes[1].set_title("(b) Spread preserved (1 = ideal)", loc="left", fontweight="bold")
axes[1].set_ylim(0, 1.15)
fig.text(0.01, 0.003, "Pooled out-of-fold results on the 777 masked training cells (seed 411). Standardized RMSE = RMSE / SD of the complete training variable.", fontsize=7, color="#6E6E6E")
fig.savefig(ROOT / "figures/figM3_imputation_performance.png", dpi=300)
fig.savefig(ROOT / "figures/figM3_imputation_performance.pdf")
plt.close(fig)

pd.set_option("display.width", 220)
print(summary.round(4).to_string(index=False))
print(perf.pivot(index="variable", columns="method", values="standardized_RMSE").round(3).to_string())
print(perf.pivot(index="variable", columns="method", values="sd_ratio").round(3).to_string())
print(reps.groupby("method")[["mean_standardized_RMSE", "mean_sd_ratio"]].agg(["mean", "std"]).round(4).to_string())
print(bounds[bounds.n_violations > 0].to_string(index=False))
