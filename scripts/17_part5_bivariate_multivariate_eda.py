"""Step 17 (Part 5) - Bivariate and multivariate EDA on the TRAINING sample only.

AI-assisted code (Claude Code, Anthropic), written under the author's direction - see the repository README (AI use and contributions).

Input : data/processed/analysis_dataset.csv, data/processed/split_assignment.csv,
        data/processed/team_game.csv (only `fgm` of TRAINING rows, used solely to explain mathematical coupling)
Output: tables/part5_*.csv, figures/fig4..fig8 and figS2..figS4 (PNG 300 DPI + PDF)

Rules: only training team-games (971 games / 1942 rows / 30 teams) are used; test rows are dropped
immediately after loading and never summarised. Team means of HHI are recomputed on the training rows
(hhi_deviation_train); the full-season Part 3 centring is not used. Correlations are descriptive
(no p-values): rows are not independent (two rows per game, repeated teams). LOWESS frac = 0.30 and
it = 3 were fixed before looking at the data. No hypothesis test, no final model, no PCA, no feature selection.
"""
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from mpl_toolkits.axes_grid1 import make_axes_locatable
from scipy.stats import chi2_contingency
from statsmodels.nonparametric.smoothers_lowess import lowess

ROOT = Path(__file__).resolve().parent.parent
T, F = ROOT / "tables", ROOT / "figures"
LOWESS_FRAC, LOWESS_IT = 0.30, 3

# ------------------------------------------------------------------ training sample (test rows dropped immediately)
split = pd.read_csv(ROOT / "data/processed/split_assignment.csv", dtype={"game_id": str})
train_keys = split.loc[split.split == "train", ["game_id", "team_id"]]
analysis = pd.read_csv(ROOT / "data/processed/analysis_dataset.csv", dtype={"game_id": str})
tr = analysis.merge(train_keys, on=["game_id", "team_id"], how="inner").copy()
del analysis
fgm = pd.read_csv(ROOT / "data/processed/team_game.csv", dtype={"game_id": str}, usecols=["game_id", "team_id", "fgm"])
tr = tr.merge(fgm, on=["game_id", "team_id"], how="left", validate="one_to_one")

checks = []
rec = lambda name, ok, detail="": checks.append({"check": name, "status": "PASS" if ok else "FAIL", "detail": detail})
test_keys = split.loc[split.split == "test", ["game_id", "team_id"]]
rec("training sample = 971 games / 1942 team-games / 30 teams", (tr.game_id.nunique(), len(tr), tr.team_id.nunique()) == (971, 1942, 30),
    f"{tr.game_id.nunique()} games, {len(tr)} rows, {tr.team_id.nunique()} teams")
rec("test sample (ids only) = 243 games / 486 team-games", (test_keys.game_id.nunique(), len(test_keys)) == (243, 486))
rec("no training game id appears in the test ids", not set(tr.game_id) & set(test_keys.game_id))
rec("every training game has both team rows", bool(tr.groupby("game_id").size().eq(2).all()))
rec("game_id kept as 10-character string", bool(tr.game_id.str.len().eq(10).all()))
rec("training rows are all model-eligible and complete in the analysis variables", bool(tr.model_eligible.eq(1).all() and tr[["est_ortg", "hhi", "rest_days", "opponent_rest_days"]].notna().all().all()))

# training-only centring
tr["mean_team_hhi_train"] = tr.groupby("team_id").hhi.transform("mean")
tr["hhi_deviation_train"] = tr.hhi - tr.mean_team_hhi_train
dev_means = tr.groupby("team_id").hhi_deviation_train.mean().abs()
rec("training team means of hhi_deviation_train = 0 (|mean| < 1e-12)", bool(dev_means.max() < 1e-12), f"max |team mean| = {dev_means.max():.1e}")
rec("hhi = hhi_deviation_train + mean_team_hhi_train (exact identity)", bool(np.allclose(tr.hhi, tr.hhi_deviation_train + tr.mean_team_hhi_train, atol=1e-15)))
tr = tr.drop(columns=["mean_team_hhi", "hhi_deviation"])   # full-season Part 3 centring is NOT used here
# mathematical constraints in the observed training data
k = tr.n_shooters
cons = {"hhi >= 1/n_shooters": (tr.hhi >= 1 / k - 1e-12), "top1 <= top2 <= 2*top1": (tr.top1_fga_share <= tr.top2_fga_share + 1e-12) & (tr.top2_fga_share <= 2 * tr.top1_fga_share + 1e-12),
        "top1^2 <= hhi <= top1": (tr.top1_fga_share ** 2 <= tr.hhi + 1e-12) & (tr.hhi <= tr.top1_fga_share + 1e-12), "n_shooters <= active_players": (tr.n_shooters <= tr.active_players)}
for name, ok in cons.items():
    rec(f"constraint holds in all training rows: {name}", bool(ok.all()), f"violations {int((~ok).sum())}")
pd.DataFrame(checks).to_csv(T / "part5_sample_checks.csv", index=False)

Y = "est_ortg"
NUMVARS = ["est_ortg", "hhi", "hhi_deviation_train", "top1_fga_share", "top2_fga_share", "n_shooters", "active_players",
           "three_point_attempt_rate", "rest_days", "opponent_rest_days", "assist_per_fga", "offensive_rebound_rate"]
SHORT = {"est_ortg": "Est. ORtg", "hhi": "HHI", "hhi_deviation_train": "HHI deviation", "top1_fga_share": "Top-1 share", "top2_fga_share": "Top-2 share",
         "n_shooters": "N shooters", "active_players": "Active players", "three_point_attempt_rate": "3PA rate", "rest_days": "Rest days",
         "opponent_rest_days": "Opp. rest days", "assist_per_fga": "AST / FGA", "offensive_rebound_rate": "OREB rate"}

# ------------------------------------------------------------------ correlations with the outcome (descriptive)
rows = []
for v in NUMVARS[1:]:
    rows.append(dict(variable=v, n=int(tr[[v, Y]].dropna().shape[0]), pearson_r=tr[v].corr(tr[Y]), spearman_rho=tr[v].corr(tr[Y], method="spearman"),
                     group={"hhi_deviation_train": "primary", "hhi": "alternative shot distribution", "top1_fga_share": "alternative shot distribution",
                            "top2_fga_share": "alternative shot distribution", "n_shooters": "alternative shot distribution",
                            "assist_per_fga": "sensitivity only (coupling)", "offensive_rebound_rate": "sensitivity only (coupling)"}.get(v, "context / playing style")))
outcome_corr = pd.DataFrame(rows)
# within-team association: both variables centred by training team means (descriptive analogue of a team fixed-effects slope)
ortg_c = tr[Y] - tr.groupby("team_id")[Y].transform("mean")
within = {"hhi_deviation_train vs team-centred est_ortg (Pearson)": tr.hhi_deviation_train.corr(ortg_c),
          "hhi_deviation_train vs team-centred est_ortg (Spearman)": tr.hhi_deviation_train.corr(ortg_c, method="spearman")}
outcome_corr.to_csv(T / "part5_outcome_correlations.csv", index=False)

# ------------------------------------------------------------------ primary relationship
x, y = tr.hhi_deviation_train.to_numpy(), tr[Y].to_numpy()
slope, intercept = np.polyfit(x, y, 1)
r2_simple = np.corrcoef(x, y)[0, 1] ** 2
lw = lowess(y, x, frac=LOWESS_FRAC, it=LOWESS_IT, return_sorted=True)
pd.DataFrame(lw, columns=["hhi_deviation_train", "lowess_est_ortg"]).to_csv(T / "part5_lowess_primary.csv", index=False)
q = pd.qcut(tr.hhi_deviation_train, 5, labels=[f"Q{i}" for i in range(1, 6)])
quint = tr.groupby(q, observed=True).agg(n=(Y, "size"), lower=("hhi_deviation_train", "min"), upper=("hhi_deviation_train", "max"),
                                          mean_hhi_dev=("hhi_deviation_train", "mean"), ortg_mean=(Y, "mean"), ortg_median=(Y, "median"),
                                          ortg_sd=(Y, "std"), ortg_q1=(Y, lambda s: s.quantile(.25)), ortg_q3=(Y, lambda s: s.quantile(.75))).reset_index(names="quintile")
quint["ortg_iqr"] = quint.ortg_q3 - quint.ortg_q1
quint.to_csv(T / "part5_hhi_dev_quintiles.csv", index=False)
team_r = tr.groupby("team_abbr").apply(lambda g: pd.Series({"n": len(g), "pearson_r": g.hhi_deviation_train.corr(g[Y]),
                                                            "spearman_rho": g.hhi_deviation_train.corr(g[Y], method="spearman")}), include_groups=False).reset_index()
team_r.to_csv(T / "part5_team_specific_correlations.csv", index=False)
tmeans = tr.groupby("team_id")[["hhi", Y]].mean()
between_r = {"POST-EDA between-team Pearson r (team mean HHI vs team mean ORtg, n = 30 teams)": tmeans.hhi.corr(tmeans[Y]),
             "POST-EDA between-team Spearman rho (team means, n = 30)": tmeans.hhi.corr(tmeans[Y], method="spearman")}
tail = {"n_|dev|>0.05": int((np.abs(x) > 0.05).sum()), "n_dev<-0.04": int((x < -0.04).sum()), "n_dev>0.04": int((x > 0.04).sum())}
primary = pd.DataFrame([
    ("n (training team-games)", len(tr)), ("pearson_r", np.corrcoef(x, y)[0, 1]), ("spearman_rho", tr.hhi_deviation_train.corr(tr[Y], method="spearman")),
    ("linear trend slope (ORtg per 1.00 HHI deviation)", slope), ("linear trend: ORtg difference per +0.01 HHI deviation (0.01*slope)", 0.01 * slope),
    ("linear trend intercept", intercept), ("R^2 of the simple descriptive line", r2_simple),
    ("hhi_deviation_train SD", x.std(ddof=1)), ("ORtg difference per +1 SD of HHI deviation (slope*SD)", slope * x.std(ddof=1)),
    ("LOWESS frac / it", f"{LOWESS_FRAC} / {LOWESS_IT}"), ("LOWESS fitted range (min, max)", f"{lw[:, 1].min():.2f}, {lw[:, 1].max():.2f}"),
    *[(k2, v2) for k2, v2 in within.items()], *[(k2, v2) for k2, v2 in between_r.items()], *[(k2, v2) for k2, v2 in tail.items()],
    ("team-specific Pearson r: min / median / max", f"{team_r.pearson_r.min():.3f} / {team_r.pearson_r.median():.3f} / {team_r.pearson_r.max():.3f}"),
    ("teams with negative / positive Pearson r", f"{int((team_r.pearson_r < 0).sum())} / {int((team_r.pearson_r > 0).sum())}"),
    ("approx. SE of a single-team r (1/sqrt(n), median n)", 1 / np.sqrt(team_r.n.median())),
], columns=["quantity", "value"])
primary.to_csv(T / "part5_primary_relationship.csv", index=False)

# ------------------------------------------------------------------ alternative measures: discrete group summaries
disc = []
for v in ["n_shooters", "active_players"]:
    g = tr.groupby(v)[Y].agg(["size", "mean", "median", "std"]).reset_index().rename(columns={v: "level", "size": "n"})
    g.insert(0, "variable", v)
    disc.append(g)
pd.concat(disc).to_csv(T / "part5_discrete_group_ortg.csv", index=False)

# ------------------------------------------------------------------ correlation matrices + strong pairs
pear = tr[NUMVARS].corr()
spear = tr[NUMVARS].corr(method="spearman")
pear.to_csv(T / "part5_corr_pearson.csv")
spear.to_csv(T / "part5_corr_spearman.csv")
pairs = []
preds = NUMVARS[1:]
for i, a in enumerate(preds):
    for b in preds[i + 1:]:
        pr, sr = pear.loc[a, b], spear.loc[a, b]
        m = max(abs(pr), abs(sr))
        pairs.append(dict(var_a=a, var_b=b, pearson_r=pr, spearman_rho=sr, max_abs=m,
                          flag=">=0.90" if m >= .9 else ">=0.80" if m >= .8 else ">=0.70" if m >= .7 else ">=0.50" if m >= .5 else ""))
pairs = pd.DataFrame(pairs).sort_values("max_abs", ascending=False)
pairs.to_csv(T / "part5_predictor_pairs.csv", index=False)

# ------------------------------------------------------------------ context variables
tr["rest_cat"] = pd.cut(tr.rest_days, [-0.5, 0.5, 1.5, 2.5, 99], labels=["0", "1", "2", "3+"])
tr["opp_rest_cat"] = pd.cut(tr.opponent_rest_days, [-0.5, 0.5, 1.5, 2.5, 99], labels=["0", "1", "2", "3+"])
grp = lambda col: tr.groupby(col, observed=True)[Y].agg(n="size", mean="mean", median="median", sd="std",
                                                          q1=lambda s: s.quantile(.25), q3=lambda s: s.quantile(.75)).reset_index().rename(columns={col: "level"})
ctx = []
for col, lab in [("rest_cat", "rest_days (grouped)"), ("opp_rest_cat", "opponent_rest_days (grouped)"), ("home_away", "home_away"), ("is_overtime", "is_overtime")]:
    g = grp(col)
    g.insert(0, "variable", lab)
    ctx.append(g)
pd.concat(ctx).to_csv(T / "part5_context_groups.csv", index=False)
rest_values = tr.rest_days.value_counts().sort_index().rename_axis("rest_days").reset_index(name="n")
rest_values.to_csv(T / "part5_rest_days_values_train.csv", index=False)
# within-game paired home-away difference (games with an identified home team)
det = tr[tr.home_away.isin(["Home", "Away"])].pivot_table(index="game_id", columns="home_away", values=Y)
det = det.dropna()
diff = det.Home - det.Away
paired = pd.DataFrame([("games with identified home team", len(det)), ("training games with Undetermined venue", int(tr[tr.home_away == "Undetermined"].game_id.nunique())),
                       ("mean(Home - Away) ORtg", diff.mean()), ("median(Home - Away)", diff.median()), ("SD of differences", diff.std(ddof=1)),
                       ("share of games where Home ORtg > Away ORtg", (diff > 0).mean()),
                       ("pooled correlation of the two rows of a game (Home vs Away ORtg)", det.Home.corr(det.Away))], columns=["quantity", "value"])
paired.to_csv(T / "part5_home_away_paired.csv", index=False)

# ------------------------------------------------------------------ categorical associations (descriptive; no p-values)
def cat_assoc(name, rowvar, colvar, data):
    ct = pd.crosstab(data[rowvar], data[colvar])
    chi2, _, dof, expected = chi2_contingency(ct, correction=False)
    n = ct.to_numpy().sum()
    v = np.sqrt(chi2 / (n * (min(ct.shape) - 1)))
    exp = pd.DataFrame(expected, index=ct.index, columns=ct.columns)
    summary = dict(association=name, rows=rowvar, cols=colvar, n=int(n), table_shape=f"{ct.shape[0]}x{ct.shape[1]}", chi2_statistic=chi2, dof=dof, cramers_v=v,
                   min_expected=float(expected.min()), pct_cells_expected_below_5=100 * float((expected < 5).mean()))
    long = []
    for r_ in ct.index:
        for c_ in ct.columns:
            long.append(dict(association=name, row=r_, col=c_, count=int(ct.loc[r_, c_]), row_pct=100 * ct.loc[r_, c_] / ct.loc[r_].sum(),
                             col_pct=100 * ct.loc[r_, c_] / ct[c_].sum(), expected=float(exp.loc[r_, c_])))
    return summary, pd.DataFrame(long), ct


ha = tr[tr.home_away.isin(["Home", "Away"])]
s1, l1, ct1 = cat_assoc("Home/Away x Rest category", "home_away", "rest_cat", ha)
s2, l2, ct2 = cat_assoc("Team x Rest category", "team_abbr", "rest_cat", tr)
b2b = ha.assign(back_to_back=np.where(ha.rest_days == 0, "back-to-back", "rested (>=1 day)"))
s3, l3, ct3 = cat_assoc("Home/Away x Back-to-back (2x2)", "home_away", "back_to_back", b2b)
a_, b_ = ct3.loc["Away", "back-to-back"], ct3.loc["Away", "rested (>=1 day)"]
c_, d_ = ct3.loc["Home", "back-to-back"], ct3.loc["Home", "rested (>=1 day)"]
s3["odds_ratio_away_vs_home_back_to_back"] = (a_ * d_) / (b_ * c_)
s1["note"] = f"Undetermined venue rows excluded from this table ({int((tr.home_away == 'Undetermined').sum())} training rows); each game contributes one Home and one Away row"
s2["note"] = "30x4 table; many small expected counts in the 3+ column; Cramer's V of large tables is upward-biased in small samples"
s3["note"] = "Odds ratio = odds of a back-to-back for away rows / home rows; descriptive (no CI, no p-value)"
pd.DataFrame([s1, s2, s3]).to_csv(T / "part5_categorical_associations.csv", index=False)
pd.concat([l1, l2, l3]).to_csv(T / "part5_contingency_tables.csv", index=False)

# ------------------------------------------------------------------ sensitivity-only: mathematical coupling
tr["fg_pct"] = tr.fgm / tr.fga
tr["ast_per_fgm"] = tr.ast / tr.fgm
coup = pd.DataFrame([
    ("assist_per_fga vs est_ortg", tr.assist_per_fga.corr(tr[Y]), tr.assist_per_fga.corr(tr[Y], method="spearman")),
    ("assist_per_fga vs FG% (FGM/FGA)", tr.assist_per_fga.corr(tr.fg_pct), tr.assist_per_fga.corr(tr.fg_pct, method="spearman")),
    ("FG% vs est_ortg (outcome component; NOT a predictor)", tr.fg_pct.corr(tr[Y]), tr.fg_pct.corr(tr[Y], method="spearman")),
    ("AST/FGM (assisted share of makes) vs est_ortg", tr.ast_per_fgm.corr(tr[Y]), tr.ast_per_fgm.corr(tr[Y], method="spearman")),
    ("offensive_rebound_rate vs est_ortg", tr.offensive_rebound_rate.corr(tr[Y]), tr.offensive_rebound_rate.corr(tr[Y], method="spearman")),
    ("offensive_rebound_rate vs est_possessions (outcome denominator)", tr.offensive_rebound_rate.corr(tr.est_possessions), tr.offensive_rebound_rate.corr(tr.est_possessions, method="spearman")),
    ("offensive_rebound_rate vs FG% (misses create rebound chances)", tr.offensive_rebound_rate.corr(tr.fg_pct), tr.offensive_rebound_rate.corr(tr.fg_pct, method="spearman")),
], columns=["pair", "pearson_r", "spearman_rho"])
rec("identity AST/FGA = (AST/FGM) * (FGM/FGA) when FGM > 0", bool(np.allclose(tr.assist_per_fga, tr.ast_per_fgm * tr.fg_pct)), "")
coup.to_csv(T / "part5_coupling_sensitivity.csv", index=False)
pd.DataFrame(checks).to_csv(T / "part5_sample_checks.csv", index=False)

# ================================================================== figures
plt.rcParams.update({"figure.facecolor": "white", "axes.facecolor": "white", "savefig.facecolor": "white", "font.family": "DejaVu Sans", "font.size": 9,
                     "axes.titlesize": 9.5, "axes.labelsize": 9, "xtick.labelsize": 8, "ytick.labelsize": 8, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.edgecolor": "#6E6E6E", "axes.linewidth": 0.8, "axes.grid": True, "grid.color": "#EDEDED", "grid.linewidth": 0.6, "axes.axisbelow": True})
NAVY, TEAL, AMBER, GREY = "#1B3A57", "#0E7C86", "#C98A1B", "#6E6E6E"
NOTE = f"Training sample only: {len(tr):,} team-games from {tr.game_id.nunique()} games (test set not used). Correlations descriptive; rows not independent."


def save(fig, name):
    fig.savefig(F / f"{name}.png", dpi=300, bbox_inches="tight")
    fig.savefig(F / f"{name}.pdf", bbox_inches="tight")
    plt.close(fig)


def scatter_lowess(ax, xv, yv, xlabel, title, alpha=0.22, s=7, zero=False):
    ax.scatter(xv, yv, s=s, alpha=alpha, color=NAVY, edgecolors="none")
    b1, b0 = np.polyfit(xv, yv, 1)
    grid = np.linspace(np.min(xv), np.max(xv), 50)
    ax.plot(grid, b0 + b1 * grid, "--", color=AMBER, linewidth=1.4, label="linear trend")
    l = lowess(yv, xv, frac=LOWESS_FRAC, it=LOWESS_IT)
    ax.plot(l[:, 0], l[:, 1], color=TEAL, linewidth=2, label=f"LOWESS (frac={LOWESS_FRAC})")
    if zero:
        ax.axvline(0, color=GREY, linewidth=1, linestyle=":")
    ax.set_xlabel(xlabel)
    ax.set_ylabel("Est. ORtg (pts / 100 est. poss.)")
    r, rho = np.corrcoef(xv, yv)[0, 1], pd.Series(xv).corr(pd.Series(yv), method="spearman")
    ax.set_title(title, loc="left", fontweight="bold")
    ax.text(0.98, 0.04, f"n = {len(xv):,}\nPearson r = {r:.3f}\nSpearman ρ = {rho:.3f}", transform=ax.transAxes, ha="right", va="bottom", fontsize=7.5,
            bbox=dict(boxstyle="round,pad=0.3", fc="white", ec="#DDDDDD", alpha=0.9))


def jitter_box(ax, data, var, xlabel, title):
    levels = sorted(data[var].unique())
    groups = [data.loc[data[var] == l, Y].to_numpy() for l in levels]
    rng = np.random.RandomState(411)
    for i, g in enumerate(groups):
        ax.scatter(i + rng.uniform(-0.18, 0.18, len(g)), g, s=4, alpha=0.18, color=NAVY, edgecolors="none")
    ax.boxplot(groups, positions=range(len(levels)), widths=0.5, showfliers=False, medianprops=dict(color=TEAL, linewidth=2),
               boxprops=dict(color=GREY), whiskerprops=dict(color=GREY), capprops=dict(color=GREY))
    ax.set_xticks(range(len(levels)))
    ax.set_xticklabels([str(int(l)) for l in levels], fontsize=7)
    ax.set_xlabel(xlabel + "  (n per level: table)")
    ax.set_ylabel("Est. ORtg")
    r, rho = data[var].corr(data[Y]), data[var].corr(data[Y], method="spearman")
    ax.set_title(title, loc="left", fontweight="bold")
    ax.text(0.98, 0.96, f"Pearson r = {r:.3f}\nSpearman ρ = {rho:.3f}", transform=ax.transAxes, ha="right", va="top", fontsize=7.5,
            bbox=dict(boxstyle="round,pad=0.3", fc="white", ec="#DDDDDD", alpha=0.9))


# ---------------- Figure 4: primary relationship
fig = plt.figure(figsize=(7.2, 7.4))
gs = fig.add_gridspec(2, 2, hspace=0.42, wspace=0.3)
ax = fig.add_subplot(gs[0, 0])
scatter_lowess(ax, x, y, "HHI deviation (training-centred)", "(a) HHI deviation vs Est. ORtg", zero=True)
ax.legend(fontsize=6.8, loc="upper left", frameon=False)
div = make_axes_locatable(ax)
axh = div.append_axes("top", size="22%", pad=0.05, sharex=ax)
axh.hist(x, bins=50, color=NAVY, alpha=0.6)
axh.tick_params(labelbottom=False, labelsize=6.5)
axh.set_ylabel("n", fontsize=7)
axh.set_yticks([100])
axh.grid(False)
ax.set_title("")
axh.set_title("(a) HHI deviation vs Est. ORtg", loc="left", fontweight="bold")
ax2 = fig.add_subplot(gs[0, 1])
hb = ax2.hexbin(x, y, gridsize=28, cmap="Blues", mincnt=1, linewidths=0.2)
ax2.plot(lw[:, 0], lw[:, 1], color=TEAL, linewidth=2)
ax2.axvline(0, color=GREY, linewidth=1, linestyle=":")
ax2.set_xlabel("HHI deviation (training-centred)")
ax2.set_ylabel("Est. ORtg")
ax2.set_title("(b) Density view (hexbin) + LOWESS", loc="left", fontweight="bold")
cb = fig.colorbar(hb, ax=ax2, fraction=0.046, pad=0.02)
cb.set_label("team-games per hexagon", fontsize=7)
cb.ax.tick_params(labelsize=6.5)
ax3 = fig.add_subplot(gs[1, 0])
qgroups = [tr.loc[q == f"Q{i}", Y].to_numpy() for i in range(1, 6)]
ax3.boxplot(qgroups, widths=0.55, showfliers=True, flierprops=dict(marker="o", markersize=2, markerfacecolor=GREY, markeredgecolor="none"),
            medianprops=dict(color=TEAL, linewidth=2), boxprops=dict(color=GREY), whiskerprops=dict(color=GREY), capprops=dict(color=GREY))
ax3.plot(range(1, 6), quint.ortg_mean, "D", color=AMBER, markersize=4, label="mean")
ax3.set_xticks(range(1, 6))
ax3.set_xticklabels([f"Q{i}\n[{r.lower:.3f},\n{r.upper:.3f}]\nn={r.n}" for i, r in zip(range(1, 6), quint.itertuples())], fontsize=6.2)
ax3.set_ylabel("Est. ORtg")
ax3.set_title("(c) Est. ORtg by HHI-deviation quintile", loc="left", fontweight="bold")
ax3.legend(fontsize=6.8, frameon=False, loc="lower right")
ax4 = fig.add_subplot(gs[1, 1])
tsort = team_r.sort_values("pearson_r").reset_index(drop=True)
se = 1 / np.sqrt(tsort.n)
ax4.hlines(range(len(tsort)), tsort.pearson_r - 2 * se, tsort.pearson_r + 2 * se, color="#C9D3DB", linewidth=1.6)
ax4.plot(tsort.pearson_r, range(len(tsort)), "o", color=NAVY, markersize=3.5)
ax4.axvline(0, color=GREY, linewidth=1, linestyle=":")
ax4.axvline(np.corrcoef(x, y)[0, 1], color=TEAL, linewidth=1.2, linestyle="--", label="pooled r")
ax4.set_yticks(range(len(tsort)))
ax4.set_yticklabels(tsort.team_abbr, fontsize=5.6)
ax4.set_xlabel("Within-team Pearson r (± 2/√n, rough)")
ax4.set_title("(d) Team-specific correlations", loc="left", fontweight="bold")
ax4.legend(fontsize=6.8, frameon=False, loc="lower right")
ax4.grid(axis="y", visible=False)
fig.text(0.01, -0.01, NOTE, fontsize=7, color=GREY)
save(fig, "fig4_hhi_deviation_and_ortg")

# ---------------- Figure 5: alternative shot-distribution measures
fig, axes = plt.subplots(2, 3, figsize=(7.6, 5.8))
fig.subplots_adjust(hspace=0.6, wspace=0.5)
scatter_lowess(axes[0, 0], tr.hhi.to_numpy(), y, "HHI (raw, between + within team)", "(a) Raw HHI", alpha=0.18, s=5)
scatter_lowess(axes[0, 1], tr.top1_fga_share.to_numpy(), y, "Top-1 FGA share", "(b) Top-1 share", alpha=0.18, s=5)
scatter_lowess(axes[0, 2], tr.top2_fga_share.to_numpy(), y, "Top-2 FGA share", "(c) Top-2 share", alpha=0.18, s=5)
jitter_box(axes[1, 0], tr, "n_shooters", "Players with ≥ 1 FGA", "(d) Number of shooters")
jitter_box(axes[1, 1], tr, "active_players", "Players with a game-log row", "(e) Active players")
a6 = axes[1, 2]
a6.scatter(tr.hhi, tr.hhi_deviation_train, s=5, alpha=0.2, color=NAVY, edgecolors="none")
a6.set_xlabel("HHI (raw)")
a6.set_ylabel("HHI deviation")
a6.set_title("(f) Raw HHI vs HHI deviation", loc="left", fontweight="bold")
a6.text(0.03, 0.96, f"r = {tr.hhi.corr(tr.hhi_deviation_train):.3f}\nHHI = dev + team mean", transform=a6.transAxes, va="top", fontsize=7.5,
        bbox=dict(boxstyle="round,pad=0.3", fc="white", ec="#DDDDDD", alpha=0.9))
for a in axes.flat[:3]:
    a.set_ylabel("Est. ORtg")
fig.text(0.01, 0.0, NOTE, fontsize=7, color=GREY)
save(fig, "fig5_alternative_shot_measures")


# ---------------- Figure 6 (Pearson) and S4 (Spearman) heatmaps
def heatmap(mat, title, name):
    labels = [SHORT[c] for c in mat.columns]
    m = mat.to_numpy()
    mask = np.triu(np.ones_like(m, dtype=bool), k=1)
    fig, ax = plt.subplots(figsize=(7.0, 6.0))
    show = np.where(mask, np.nan, m)
    im = ax.imshow(show, cmap="RdBu_r", vmin=-1, vmax=1)
    for i in range(len(labels)):
        for j in range(len(labels)):
            if not mask[i, j]:
                ax.text(j, i, f"{m[i, j]:.2f}", ha="center", va="center", fontsize=6.6, color="white" if abs(m[i, j]) > 0.6 else "#222222")
    ax.set_xticks(range(len(labels)))
    ax.set_yticks(range(len(labels)))
    ax.set_xticklabels(labels, rotation=45, ha="right", fontsize=7.5)
    ax.set_yticklabels(labels, fontsize=7.5)
    ax.grid(False)
    for sp in ax.spines.values():
        sp.set_visible(False)
    cb = fig.colorbar(im, ax=ax, fraction=0.04, pad=0.02)
    cb.set_label("correlation", fontsize=8)
    ax.set_title(title, loc="left", fontweight="bold")
    fig.text(0.01, -0.06, NOTE, fontsize=7, color=GREY)
    save(fig, name)


heatmap(pear, "Pearson correlations (training sample)", "fig6_correlation_heatmap_pearson")
heatmap(spear, "Spearman rank correlations (training sample)", "figS4_correlation_heatmap_spearman")

# ---------------- Figure S2: shot-measure scatter matrix with mathematical bounds
sv = ["hhi", "top1_fga_share", "top2_fga_share", "n_shooters"]
fig, axes = plt.subplots(4, 4, figsize=(7.2, 7.0))
fig.subplots_adjust(hspace=0.15, wspace=0.15)
for i, a in enumerate(sv):
    for j, b in enumerate(sv):
        ax = axes[i, j]
        if i == j:
            ax.hist(tr[a], bins=30, color=NAVY, alpha=0.6)
        elif i > j:
            ax.scatter(tr[b], tr[a], s=3, alpha=0.18, color=NAVY, edgecolors="none")
            g = np.linspace(tr[b].min(), tr[b].max(), 100)
            if (a, b) == ("hhi", "top1_fga_share"):
                ax.plot(g, g, color=AMBER, lw=1)
                ax.plot(g, g ** 2, color=AMBER, lw=1)
            if (a, b) == ("top2_fga_share", "top1_fga_share"):
                ax.plot(g, g, color=AMBER, lw=1)
                ax.plot(g, 2 * g, color=AMBER, lw=1)
            if (a, b) == ("n_shooters", "hhi"):
                gg = np.linspace(tr.hhi.min(), tr.hhi.max(), 100)
                ax.plot(gg, 1 / gg, color=AMBER, lw=1)
                ax.set_ylim(tr.n_shooters.min() - 0.5, tr.n_shooters.max() + 0.5)
        else:
            ax.axis("off")
            ax.text(0.5, 0.5, f"r = {pear.loc[a, b]:.2f}\nρ = {spear.loc[a, b]:.2f}", ha="center", va="center", fontsize=9, transform=ax.transAxes)
        if i == 3:
            ax.set_xlabel(SHORT[b], fontsize=8)
        else:
            ax.tick_params(labelbottom=False)
        if j == 0:
            ax.set_ylabel(SHORT[a], fontsize=8)
        else:
            ax.tick_params(labelleft=False)
        ax.tick_params(labelsize=6.5)
fig.suptitle("Shot-distribution measures: pairwise structure (amber = mathematical bounds)", x=0.01, ha="left", fontsize=9.5, fontweight="bold")
fig.text(0.01, 0.0, NOTE + " Bounds: top1² ≤ HHI ≤ top1; top1 ≤ top2 ≤ 2·top1; HHI ≥ 1/n.", fontsize=6.8, color=GREY)
save(fig, "figS2_shot_measures_pairplot")


# ---------------- Figure 7: context and playing style
def group_box(ax, col, order, title, xlabel):
    groups = [tr.loc[tr[col].astype(str) == o, Y].to_numpy() for o in order]
    rng = np.random.RandomState(411)
    for i, g in enumerate(groups):
        ax.scatter(i + rng.uniform(-0.18, 0.18, len(g)), g, s=4, alpha=0.18, color=NAVY, edgecolors="none")
    ax.boxplot(groups, positions=range(len(order)), widths=0.5, showfliers=False, medianprops=dict(color=TEAL, linewidth=2),
               boxprops=dict(color=GREY), whiskerprops=dict(color=GREY), capprops=dict(color=GREY))
    ax.plot(range(len(order)), [g.mean() for g in groups], "D", color=AMBER, markersize=4)
    ax.set_xticks(range(len(order)))
    ax.set_xticklabels([f"{o}\nn={len(g)}" for o, g in zip(order, groups)], fontsize=6.2)
    ax.set_xlabel(xlabel)
    ax.set_ylabel("Est. ORtg")
    ax.set_title(title, loc="left", fontweight="bold")


fig, axes = plt.subplots(2, 3, figsize=(7.6, 6.0))
fig.subplots_adjust(hspace=0.7, wspace=0.5)
scatter_lowess(axes[0, 0], tr.three_point_attempt_rate.to_numpy(), y, "3PA / FGA", "(a) 3PA rate", alpha=0.18, s=5)
group_box(axes[0, 1], "rest_cat", ["0", "1", "2", "3+"], "(b) Rest days", "Rest days (grouped)")
group_box(axes[0, 2], "opp_rest_cat", ["0", "1", "2", "3+"], "(c) Opponent rest days", "Opp. rest days (grouped)")
group_box(axes[1, 0], "home_away", ["Home", "Away", "Undetermined"], "(d) Venue role", "")
axes[1, 0].set_xticklabels([t.get_text().replace("Undetermined", "Undeter-\nmined") for t in axes[1, 0].get_xticklabels()], fontsize=6.5)
ad = axes[1, 1]
ad.hist(diff, bins=35, color=NAVY, alpha=0.65)
ad.axvline(0, color=GREY, linestyle=":", linewidth=1)
ad.axvline(diff.mean(), color=AMBER, linestyle="--", linewidth=1.4, label=f"mean {diff.mean():+.2f}")
ad.set_xlabel("Home ORtg − Away ORtg (same game)")
ad.set_ylabel("Games")
ad.set_title("(e) Home − Away", loc="left", fontweight="bold")
ad.legend(fontsize=6.8, frameon=False)
group_box(axes[1, 2], "is_overtime", ["0", "1"], "(f) Overtime", "Overtime (0 = no, 1 = yes)")
fig.text(0.01, -0.01, NOTE, fontsize=7, color=GREY)
save(fig, "fig7_context_and_ortg")

# ---------------- Figure 8: categorical associations (stacked percentages)
CAT_COLORS = ["#1B3A57", "#2F6F8F", "#7FB3C8", "#C98A1B"]
fig, axes = plt.subplots(1, 2, figsize=(7.4, 4.4), gridspec_kw={"width_ratios": [1, 3.2]})
fig.subplots_adjust(wspace=0.25, bottom=0.22)
rp = ct1.div(ct1.sum(axis=1), axis=0) * 100
bottom = np.zeros(len(rp))
for j, c in enumerate(rp.columns):
    axes[0].bar(rp.index, rp[c], bottom=bottom, color=CAT_COLORS[j], label=str(c), width=0.6)
    bottom += rp[c].to_numpy()
axes[0].set_ylabel("% of team-games")
axes[0].set_title(f"(a) Venue × rest\nCramér's V = {s1['cramers_v']:.3f}", loc="left", fontweight="bold", fontsize=8.5)
axes[0].set_xticks(range(len(rp.index)))
axes[0].set_xticklabels([f"{i}\n(n={int(ct1.loc[i].sum())})" for i in rp.index], fontsize=7)
rp2 = ct2.div(ct2.sum(axis=1), axis=0) * 100
rp2 = rp2.sort_values("0", ascending=False)
bottom = np.zeros(len(rp2))
for j, c in enumerate(rp2.columns):
    axes[1].bar(range(len(rp2)), rp2[c], bottom=bottom, color=CAT_COLORS[j], label=f"rest {c}", width=0.75)
    bottom += rp2[c].to_numpy()
axes[1].set_xticks(range(len(rp2)))
axes[1].set_xticklabels(rp2.index, rotation=90, fontsize=6.3)
axes[1].set_title(f"(b) Team × rest, sorted by back-to-back %\nCramér's V = {s2['cramers_v']:.3f}; {s2['pct_cells_expected_below_5']:.0f}% of expected counts < 5", loc="left", fontweight="bold", fontsize=8.5)
axes[1].legend(fontsize=6.8, frameon=False, ncol=4, loc="upper center", bbox_to_anchor=(0.5, -0.14))
for a in axes:
    a.grid(axis="x", visible=False)
    a.set_ylim(0, 100)
fig.text(0.01, -0.04, NOTE + "\nCramér's V is descriptive; chi-square p-values are not reported (dependent rows).", fontsize=6.8, color=GREY)
save(fig, "fig8_categorical_associations")

# ---------------- Figure S3: sensitivity-only (mathematical coupling)
fig, axes = plt.subplots(1, 2, figsize=(7.2, 3.3))
fig.subplots_adjust(wspace=0.3)
scatter_lowess(axes[0], tr.assist_per_fga.to_numpy(), y, "AST / FGA", "(a) Assists per FGA (coupled)", alpha=0.18, s=5)
scatter_lowess(axes[1], tr.offensive_rebound_rate.to_numpy(), y, "OREB / (OREB + opp. DREB)", "(b) OREB rate (coupled)", alpha=0.18, s=5)
fig.text(0.01, -0.04, NOTE + " Sensitivity-only variables: mechanical links with the outcome.", fontsize=6.8, color=GREY)
save(fig, "figS3_sensitivity_coupled_variables")

pd.set_option("display.width", 220)
print(pd.DataFrame(checks).to_string(max_colwidth=80))
print(primary.to_string(index=False))
print(outcome_corr.round(3).to_string(index=False))
print(quint.round(3).to_string(index=False))
print(pairs.head(12).round(3).to_string(index=False))
print(pd.concat(ctx).round(2).to_string(index=False))
print(paired.round(3).to_string(index=False))
print(pd.DataFrame([s1, s2, s3]).drop(columns=["note"]).round(4).to_string(index=False))
print(coup.round(3).to_string(index=False))
print(rest_values.to_string(index=False))
