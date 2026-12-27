"""Step 15 (Part 4) - Missingness inventory, controlled artificial MCAR mask (training rows only), EDA before imputation.

AI-assisted code (Claude Code, Anthropic), written under the author's direction - see the repository README (AI use and contributions).

Input : data/processed/analysis_dataset.csv, data/processed/split_assignment.csv, tables/missing_values_summary.csv
Output: tables/missingness_inventory.csv         existing missingness, separated by type (genuine / structural / undefined ratio / zero / unknown category)
        data/processed/analysis_train_mcar5.csv  TRAINING rows with ~5 % of the selected predictor cells blanked (full-season mean_team_hhi/hhi_deviation dropped)
        data/processed/mcar_mask_train_seed411.csv  masked positions + ORIGINAL values (kept separately)
        tables/mcar_design.csv                   seed, denominator, counts, variable rationale
        tables/missingness_by_variable.csv, missingness_patterns.csv, missingness_row_counts.csv,
        tables/missingness_vs_observed_smd.csv, observed_distribution_summary.csv
        figures/figM1_missingness_overview.(png|pdf)

Masking, EDA and all value-based computations use TRAINING rows only; test-row values are not used. (Exception: the inventory of EXISTING missing/zero/undetermined entries re-counts descriptive totals over the whole dataset; it does not influence any method choice.) The original dataset is not modified.
"""
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
SEED = 411
TARGET_RATE = 0.05

analysis = pd.read_csv(ROOT / "data/processed/analysis_dataset.csv", dtype={"game_id": str})
split = pd.read_csv(ROOT / "data/processed/split_assignment.csv", dtype={"game_id": str})
base_missing = pd.read_csv(ROOT / "tables/missing_values_summary.csv")

# Variables that may be masked: numeric predictor candidates that are NOT deterministic functions of another column,
# NOT linked to the opponent's row, NOT the dependent variable or one of its components, and NOT full-season quantities.
MASK_VARS = {
    "hhi": "primary concentration measure of the shot distribution (predictor candidate)",
    "top1_fga_share": "shot-distribution predictor candidate",
    "top2_fga_share": "shot-distribution predictor candidate",
    "n_shooters": "shot-distribution predictor candidate (count)",
    "active_players": "team-characteristic predictor candidate (count)",
    "three_point_attempt_rate": "playing-style predictor candidate",
    "assist_per_fga": "playing-style predictor candidate",
    "offensive_rebound_rate": "playing-style predictor candidate",
}
NOT_MASKED = {
    "est_ortg / est_possessions / pts and raw components": "dependent variable and its components (never masked, never used as imputation predictor)",
    "mean_team_hhi, hhi_deviation": "full-season quantities; hhi_deviation = hhi - mean_team_hhi is a deterministic function of hhi, so masking hhi but keeping it would let hhi be recomputed exactly; both are dropped from the modelling file",
    "rest_days, opponent_rest_days": "opponent_rest_days of a team-game equals rest_days of the opponent's row in the same game, so a masked value could be copied back from the other row; they stay fully observed",
    "game_id, team_id, team_abbr, opponent_*, game_date": "identifiers and dates",
    "home_away, is_overtime, ot_periods": "categorical / event variables",
    "split, model_eligible": "assignment and eligibility flags",
}

# ================================================================== A. inventory of EXISTING missingness
eligible = analysis[analysis.model_eligible == 1]
n_elig = len(eligible)
nan_cols_elig = eligible.isna().sum()
genuine_elig = int(nan_cols_elig.sum())
nan_all = analysis.isna().sum()
inv = [
    dict(category="Genuine missing observation", table="analysis_dataset (model-eligible rows)", variable="all 35 columns", count=genuine_elig,
         denominator=n_elig * analysis.shape[1], meaning="Cells that are empty although the quantity exists",
         random_missingness="n/a (none exist)", handling="None needed: no genuine missing cell in the eligible analysis data"),
]
for col in ["rest_days", "opponent_rest_days"]:
    inv.append(dict(category="Structural missingness", table="analysis_dataset (all 2460 rows)", variable=col, count=int(nan_all[col]), denominator=len(analysis),
                    meaning="No previous game exists for the team's (or opponent's) season opener, so the quantity is undefined",
                    random_missingness="No", handling="Not imputed; both team rows of these games are excluded (model_eligible = 0). In the eligible rows: "
                                                      f"{int(nan_cols_elig[col])} missing"))
for r in base_missing[(base_missing.n_missing > 0)].itertuples():
    inv.append(dict(category="Undefined mathematical ratio", table=r.table, variable=r.column, count=int(r.n_missing), denominator=np.nan,
                    meaning="0/0: the percentage is undefined because the number of attempts is 0 (not a true zero, not random missingness)",
                    random_missingness="No", handling="Not part of the analysis dataset; never imputed"))
inv.append(dict(category="Zero value (true zero)", table="analysis_dataset (eligible)", variable="rest_days", count=int((eligible.rest_days == 0).sum()), denominator=n_elig,
                meaning="Back-to-back game: genuinely 0 rest days", random_missingness="No (observed value)", handling="Kept as observed"))
pg = pd.read_csv(ROOT / "data/processed/player_game.csv", usecols=["minutes", "fg3a", "fta"])
inv.append(dict(category="Zero value (true zero)", table="player_game", variable="minutes", count=int((pg.minutes == 0).sum()), denominator=len(pg),
                meaning="Rounded minutes = 0 (played less than a minute); not a DNP and not missing", random_missingness="No (observed value)", handling="Kept; not removed"))
inv.append(dict(category="Zero value (true zero)", table="player_game", variable="fg3a / fta", count=int((pg.fg3a == 0).sum()), denominator=len(pg),
                meaning="Rows with 0 three-point attempts (true zero); with 0 attempts the percentage is undefined (see above). fta == 0 rows: " + str(int((pg.fta == 0).sum())),
                random_missingness="No (observed value)", handling="Kept as observed"))
inv.append(dict(category="Unknown categorical value", table="analysis_dataset", variable="home_away = Undetermined", count=int((analysis.home_away == "Undetermined").sum()), denominator=len(analysis),
                meaning="Home team could not be identified in 5 games; stored as an explicit category, not as an empty cell", random_missingness="No",
                handling="Kept as its own category; not recoded to neutral; not imputed"))
pd.DataFrame(inv).to_csv(ROOT / "tables/missingness_inventory.csv", index=False)

# ================================================================== B. controlled MCAR mask on TRAINING rows
train_keys = split[split.split == "train"][["game_id", "team_id"]]
train = analysis.merge(train_keys, on=["game_id", "team_id"], how="inner").sort_values(["game_date", "game_id", "team_id"]).reset_index(drop=True)
assert len(train) == 1942 and train.model_eligible.eq(1).all()
vars_ = list(MASK_VARS)
truth = train[vars_].copy()
assert truth.isna().sum().sum() == 0, "selected variables must be complete before masking"

n_cells = truth.shape[0] * truth.shape[1]
n_mask = int(round(TARGET_RATE * n_cells))
rng = np.random.RandomState(SEED)
flat = np.sort(rng.choice(n_cells, size=n_mask, replace=False))
mask = np.zeros(n_cells, dtype=bool)
mask[flat] = True
mask = mask.reshape(truth.shape)
masked = truth.mask(pd.DataFrame(mask, columns=vars_))

mask_long = []
for j, v in enumerate(vars_):
    for i in np.where(mask[:, j])[0]:
        mask_long.append(dict(game_id=train.game_id.iloc[i], team_id=int(train.team_id.iloc[i]), variable=v, original_value=float(truth.iloc[i, j]), seed=SEED))
pd.DataFrame(mask_long).to_csv(ROOT / "data/processed/mcar_mask_train_seed411.csv", index=False)

model_file = train.drop(columns=["mean_team_hhi", "hhi_deviation"]).copy()
model_file[vars_] = masked
model_file.to_csv(ROOT / "data/processed/analysis_train_mcar5.csv", index=False)

per_var_masked = mask.sum(axis=0)
design = [
    ("seed", SEED, "numpy.random.RandomState(seed).choice(n_cells, n_mask, replace=False) over the row-major flattened training matrix"),
    ("mechanism", "MCAR (by experimental design)", "every cell of the selected variables has the same probability of being masked, independent of any value"),
    ("rows (denominator part 1)", truth.shape[0], "model-eligible TRAINING team-games only (1942); test rows are not touched"),
    ("variables (denominator part 2)", truth.shape[1], ", ".join(vars_)),
    ("cells in denominator", n_cells, "training rows x selected variables (NOT all 2460 x 35 cells of the dataset)"),
    ("target rate", TARGET_RATE, "5 % of the selected predictor cells (course asks for 5-10 %)"),
    ("cells masked", n_mask, "round(0.05 x denominator); exactly this many cells, drawn without replacement"),
    ("achieved rate (of denominator)", n_mask / n_cells, ""),
    ("rows with >= 1 masked cell", int(mask.any(axis=1).sum()), ""),
    ("max masked cells in one row", int(mask.sum(axis=1).max()), "out of 8 selected variables"),
]
design += [(f"masked cells: {v}", int(per_var_masked[j]), MASK_VARS[v]) for j, v in enumerate(vars_)]
design += [(f"NOT masked: {k}", "", why) for k, why in NOT_MASKED.items()]
pd.DataFrame(design, columns=["item", "value", "note"]).to_csv(ROOT / "tables/mcar_design.csv", index=False)

# ================================================================== C. EDA BEFORE imputation (training rows, masked data)
by_var = pd.DataFrame({"variable": vars_, "n_rows": len(masked), "n_missing": masked.isna().sum().values})
by_var["pct_missing"] = 100 * by_var.n_missing / by_var.n_rows
by_var["n_observed"] = by_var.n_rows - by_var.n_missing
by_var.to_csv(ROOT / "tables/missingness_by_variable.csv", index=False)

row_counts = masked.isna().sum(axis=1).value_counts().sort_index().rename_axis("missing_cells_in_row").reset_index(name="n_rows")
row_counts["pct_rows"] = 100 * row_counts.n_rows / len(masked)
row_counts.to_csv(ROOT / "tables/missingness_row_counts.csv", index=False)

pattern = masked.isna().apply(lambda r: "+".join(c for c in vars_ if r[c]) or "(complete)", axis=1)
patterns = pattern.value_counts().rename_axis("pattern").reset_index(name="n_rows")
patterns["pct_rows"] = 100 * patterns.n_rows / len(masked)
patterns.to_csv(ROOT / "tables/missingness_patterns.csv", index=False)

# missingness indicator vs observed characteristics: standardized mean difference (descriptive, not a test)
aux = train.copy()
aux["is_home"] = (aux.home_away == "Home").astype(float)
aux.loc[aux.home_away == "Undetermined", "is_home"] = np.nan
others = vars_ + ["rest_days", "opponent_rest_days", "is_overtime", "is_home"]
smd_rows = []
for v in vars_:
    miss = masked[v].isna()
    for w in others:
        if w == v:
            continue
        x = masked[w] if w in vars_ else aux[w]
        a, b = x[miss].dropna(), x[~miss].dropna()
        pooled = np.sqrt((a.var(ddof=1) + b.var(ddof=1)) / 2)
        smd_rows.append(dict(missing_variable=v, compared_with=w, n_missing_group=len(a), n_observed_group=len(b),
                             mean_missing_group=a.mean(), mean_observed_group=b.mean(), smd=(a.mean() - b.mean()) / pooled))
smd = pd.DataFrame(smd_rows)
smd.to_csv(ROOT / "tables/missingness_vs_observed_smd.csv", index=False)

obs_rows = []
for v in vars_:
    for label, series in [("original (complete training data)", truth[v]), ("after artificial missingness (observed cells only)", masked[v].dropna())]:
        obs_rows.append(dict(variable=v, dataset=label, n=len(series), mean=series.mean(), sd=series.std(ddof=1), median=series.median(),
                             q1=series.quantile(.25), q3=series.quantile(.75), min=series.min(), max=series.max()))
pd.DataFrame(obs_rows).to_csv(ROOT / "tables/observed_distribution_summary.csv", index=False)

# ================================================================== figure M1
plt.rcParams.update({"figure.facecolor": "white", "axes.facecolor": "white", "savefig.facecolor": "white", "font.family": "DejaVu Sans", "font.size": 9,
                     "axes.titlesize": 9.5, "axes.labelsize": 9, "xtick.labelsize": 8, "ytick.labelsize": 8, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.edgecolor": "#6E6E6E", "axes.linewidth": 0.8})
TEAL, NAVY, GREY = "#0E7C86", "#13315C", "#6E6E6E"
SHORT = {"hhi": "HHI", "top1_fga_share": "top-1 share", "top2_fga_share": "top-2 share", "n_shooters": "n shooters", "active_players": "active players",
         "three_point_attempt_rate": "3PA rate", "assist_per_fga": "AST / FGA", "offensive_rebound_rate": "OREB rate"}
fig = plt.figure(figsize=(7.2, 4.6))
gs = fig.add_gridspec(2, 2, width_ratios=[1.25, 1], height_ratios=[1, 1], hspace=0.55, wspace=0.38)
ax = fig.add_subplot(gs[:, 0])
ax.imshow(masked.isna().to_numpy(), aspect="auto", cmap=matplotlib.colors.ListedColormap(["#EEF3F6", TEAL]), interpolation="nearest")
ax.set_xticks(range(len(vars_)))
ax.set_xticklabels([SHORT[v] for v in vars_], rotation=45, ha="right", fontsize=7.5)
ax.set_ylabel(f"Team-games in training set (n = {len(masked):,}), by date")
ax.set_title("(a) Missingness map (teal = masked cell)", loc="left", fontweight="bold")
ax2 = fig.add_subplot(gs[0, 1])
ax2.barh(range(len(vars_)), by_var.pct_missing, color=NAVY, alpha=0.8)
ax2.axvline(100 * n_mask / n_cells, color=TEAL, linestyle="--", linewidth=1.2)
ax2.set_yticks(range(len(vars_)))
ax2.set_yticklabels([SHORT[v] for v in vars_], fontsize=7.5)
ax2.invert_yaxis()
ax2.set_xlabel("Missing cells (% of the variable's training rows)")
ax2.set_title("(b) Missing percentage by variable", loc="left", fontweight="bold")
ax2.text(100 * n_mask / n_cells + 0.08, -0.45, f"overall {100 * n_mask / n_cells:.1f}%", color=TEAL, fontsize=7.5, va="bottom")
ax3 = fig.add_subplot(gs[1, 1])
ax3.bar(row_counts.missing_cells_in_row.astype(str), row_counts.n_rows, color=NAVY, alpha=0.8)
for x, y in zip(row_counts.missing_cells_in_row.astype(str), row_counts.n_rows):
    ax3.text(x, y, f"{y:,}", ha="center", va="bottom", fontsize=7)
ax3.set_xlabel("Masked cells in a team-game (out of 8 variables)")
ax3.set_ylabel("Team-games")
ax3.set_title("(c) Missing cells per team-game", loc="left", fontweight="bold")
ax3.margins(y=0.12)
fig.text(0.01, -0.06, f"Artificial MCAR: {n_mask:,} of {n_cells:,} cells ({1942:,} training team-games x 8 variables), seed {SEED}.", fontsize=7, color=GREY)
FIG = ROOT / "figures"
fig.savefig(FIG / "figM1_missingness_overview.png", dpi=300, bbox_inches="tight")
fig.savefig(FIG / "figM1_missingness_overview.pdf", bbox_inches="tight")
plt.close(fig)

print(f"masked {n_mask} of {n_cells} cells ({100 * n_mask / n_cells:.2f}%), seed {SEED}")
print(by_var.round(2).to_string(index=False))
print(row_counts.to_string(index=False))
print("patterns (top 5):"); print(patterns.head(5).to_string(index=False))
print("max |SMD|:", smd.smd.abs().max().round(3), "| comparisons:", len(smd), "| share |SMD|>0.2:", round((smd.smd.abs() > 0.2).mean(), 3))
