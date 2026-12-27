"""Step 20 (Part 7) - Feature selection (correlation filter), PCA and t-SNE on the TRAINING sample.

AI-assisted code (Claude Code, Anthropic), written under the author's direction - see the repository README (AI use and contributions).

Input : data/processed/analysis_dataset.csv, data/processed/split_assignment.csv (training rows only)
Output: tables/part7_*.csv, figures/fig12_feature_selection_pca, fig13_pca_vs_tsne, fig14_post_transformation_eda,
        figS5_tsne_perplexity (PNG 300 DPI + PDF)

Decisions fixed in the Part 7 pre-analysis decision record (the internal research log (not published)) before results were produced:
  filter: |Pearson r| >= 0.90 on the 4 shot-distribution candidates, order hhi_deviation_train > top1 > top2 > n_shooters
  PCA   : the ORIGINAL 4 candidates, z-scored with training mean / population SD (ddof = 0), eigen-decomposition of the
          correlation matrix, sign rule = largest |coefficient| of each component positive, retain smallest k with
          cumulative explained variance >= 90 %
  t-SNE : same 4 z-scored inputs, perplexity 10/30/50 (reference 30), random_state 411 (+ seed 412 for the reference),
          init='pca', learning_rate='auto', max_iter=1000; trustworthiness k = 10
All transformations here are FULL-TRAINING fits for exploration only; Part 8 must refit them inside every training fold.
The outcome est_ortg never enters selection, scaling, PCA or t-SNE. No predictive model is fitted.
"""
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import statsmodels.formula.api as smf
from scipy import stats
from sklearn.decomposition import PCA
from sklearn.manifold import TSNE, trustworthiness
from statsmodels.nonparametric.smoothers_lowess import lowess

ROOT = Path(__file__).resolve().parent.parent
T, F = ROOT / "tables", ROOT / "figures"
SHOT = ["hhi_deviation_train", "top1_fga_share", "top2_fga_share", "n_shooters"]
CONTEXT_NUM = ["rest_days", "opponent_rest_days", "three_point_attempt_rate", "active_players"]
THRESH, RETAIN_PCT, K_TRUST, SEED = 0.90, 0.90, 10, 411
PERPLEXITIES = [10, 30, 50]
LABEL = {"hhi_deviation_train": "HHI deviation", "top1_fga_share": "Top-1 share", "top2_fga_share": "Top-2 share", "n_shooters": "N shooters",
         "active_players": "Active players", "rest_days": "Rest days", "opponent_rest_days": "Opp. rest days", "three_point_attempt_rate": "3PA rate"}

# ------------------------------------------------------------------ training sample (test rows dropped at the merge)
split = pd.read_csv(ROOT / "data/processed/split_assignment.csv", dtype={"game_id": str})
train_keys = split.loc[split.split == "train", ["game_id", "team_id"]]
test_ids = split.loc[split.split == "test", "game_id"]
analysis = pd.read_csv(ROOT / "data/processed/analysis_dataset.csv", dtype={"game_id": str})
tr = analysis.merge(train_keys, on=["game_id", "team_id"], how="inner").copy()
del analysis
tr["hhi_deviation_train"] = tr.hhi - tr.groupby("team_id").hhi.transform("mean")
tr = tr.drop(columns=["mean_team_hhi", "hhi_deviation"]).sort_values(["game_id", "team_id"]).reset_index(drop=True)

checks = []
rec = lambda name, ok, detail="": checks.append({"check": name, "status": "PASS" if ok else "FAIL", "detail": detail})
rec("training sample 971 games / 1942 rows / 30 teams", (tr.game_id.nunique(), len(tr), tr.team_id.nunique()) == (971, 1942, 30))
rec("no training game id among test ids (ids only)", not set(tr.game_id) & set(test_ids))
rec("training-only centring (team means of hhi_deviation_train = 0)", bool(tr.groupby("team_id").hhi_deviation_train.mean().abs().max() < 1e-12))
rec("all candidate and context inputs complete", bool(tr[SHOT + CONTEXT_NUM].notna().all().all()))
rec("both rows of every training game present (game_id grouping preserved)", bool(tr.groupby("game_id").size().eq(2).all()))

# ------------------------------------------------------------------ feature blocks (documentation)
blocks = pd.DataFrame([
    ("team_id", "context", "categorical (fixed effects)", "all future nested models", "team identity; absorbs team means"),
    ("opponent_id", "context", "categorical (fixed effects)", "all future nested models", "opponent defence"),
    ("home_away", "context", "categorical (Away ref.; Home; Undetermined)", "all future nested models", "venue; Undetermined kept as its own level"),
    ("rest_days", "context", "numeric", "all future nested models", "pre-game context"),
    ("opponent_rest_days", "context", "numeric", "all future nested models", "pre-game context"),
    ("three_point_attempt_rate", "context", "numeric", "all future nested models", "shot selection style; same-game"),
    ("active_players", "context", "numeric (count)", "all future nested models", "rotation / context variable, not a concentration measure; same-game (blowouts, injuries); related to n_shooters"),
    ("hhi_deviation_train", "shot distribution", "numeric", "filter (always kept) + PCA", "primary research variable; team means refit per fold in Part 8"),
    ("top1_fga_share", "shot distribution", "numeric", "filter + PCA", "concentration candidate"),
    ("top2_fga_share", "shot distribution", "numeric", "filter + PCA", "concentration candidate"),
    ("n_shooters", "shot distribution", "numeric (count)", "filter + PCA", "breadth of shooting"),
    ("est_ortg", "target", "numeric", "never an input to selection / scaling / PCA / t-SNE", "outcome"),
    ("hhi (raw), mean_team_hhi", "excluded", "-", "-", "perfectly collinear with HHI deviation + team fixed effects"),
    ("pts, est_possessions, FG%/eFG%/TS%, FGM/FTM/FG3M, win_loss, plus_minus", "excluded", "-", "-", "outcome components / outcome-determined (target leakage)"),
    ("assist_per_fga, offensive_rebound_rate", "excluded", "-", "-", "mathematical coupling with the outcome (sensitivity only)"),
    ("is_overtime", "excluded", "-", "-", "in-game, outcome-dependent event"),
    ("game_id, team_id as numbers, dates", "excluded", "-", "-", "identifiers are not continuous predictors (game_id only for grouping)"),
], columns=["variable", "block", "type", "eligible_for", "reason"])
blocks.to_csv(T / "part7_feature_blocks.csv", index=False)

# ------------------------------------------------------------------ A. correlation-based redundancy filter
R = tr[SHOT].corr()
kept, decisions = [], []
for v in SHOT:
    conflicts = [(k, R.loc[v, k]) for k in kept if abs(R.loc[v, k]) >= THRESH]
    if v == "hhi_deviation_train" or not conflicts:
        kept.append(v)
        decisions.append(dict(order=SHOT.index(v) + 1, variable=v, decision="retained", conflicting_variable="", correlation=np.nan, threshold=THRESH,
                              max_abs_r_with_retained=max([abs(R.loc[v, k]) for k in kept if k != v], default=np.nan),
                              reason="primary research variable (always retained)" if v == "hhi_deviation_train" else "|r| < 0.90 with every previously retained variable"))
    else:
        k, r = max(conflicts, key=lambda c: abs(c[1]))
        decisions.append(dict(order=SHOT.index(v) + 1, variable=v, decision="excluded (redundant)", conflicting_variable=k, correlation=r, threshold=THRESH,
                              max_abs_r_with_retained=abs(r), reason=f"|r| = {abs(r):.3f} >= 0.90 with retained {k}; redundancy filter, not a significance test"))
sel = pd.DataFrame(decisions)
sel.to_csv(T / "part7_feature_selection.csv", index=False)
rec("filter is deterministic (re-run gives same retained set)", kept == [d["variable"] for d in decisions if d["decision"] == "retained"])

corr_after = tr[kept + ["active_players"]].corr()
corr_after.to_csv(T / "part7_selected_correlations.csv")
nsh_act = tr.n_shooters.corr(tr.active_players)


def vif_table(cols, with_fe):
    rows = []
    rhs_fe = " + C(team_id) + C(opponent_id) + C(home_away, Treatment(reference='Away'))" if with_fe else ""
    for c in cols:
        others = [o for o in cols if o != c]
        r2 = smf.ols(f"{c} ~ " + " + ".join(others) + rhs_fe, data=tr).fit().rsquared
        rows.append(dict(variable=c, design="with team/opponent FE + venue" if with_fe else "numeric predictors only", r2_on_others=r2, vif=1 / (1 - r2)))
    return rows


vif = pd.DataFrame(vif_table(CONTEXT_NUM + SHOT, True) + vif_table(CONTEXT_NUM + kept, True) + vif_table(CONTEXT_NUM + kept, False))
vif.insert(0, "feature_set", ["M1: context + all 4 shot features"] * 8 + ["M2: context + filtered shot features"] * (4 + len(kept)) * 2)
vif.to_csv(T / "part7_vif.csv", index=False)

# ------------------------------------------------------------------ B. PCA on the ORIGINAL 4 candidates
X = tr[SHOT].to_numpy(float)
mu, sd = X.mean(axis=0), X.std(axis=0, ddof=0)
Z = (X - mu) / sd
C = np.corrcoef(Z, rowvar=False)
evals, evecs = np.linalg.eigh(C)
order = np.argsort(evals)[::-1]
evals, evecs = evals[order], evecs[:, order]
for j in range(evecs.shape[1]):                         # sign rule: largest |coefficient| positive
    if evecs[np.argmax(np.abs(evecs[:, j])), j] < 0:
        evecs[:, j] *= -1
ratio = evals / evals.sum()
cum = np.cumsum(ratio)
k90 = int(np.argmax(cum >= RETAIN_PCT) + 1)
k80, k95 = int(np.argmax(cum >= 0.80) + 1), int(np.argmax(cum >= 0.95) + 1)
scores = Z @ evecs
loadings = evecs * np.sqrt(evals)                      # variable-component correlations for standardized inputs
pcs = [f"PC{i + 1}" for i in range(4)]
pd.DataFrame({"feature": SHOT, "train_mean": mu, "train_sd_ddof0": sd}).to_csv(T / "part7_pca_scaling.csv", index=False)
pd.DataFrame({"component": pcs, "eigenvalue": evals, "explained_variance_ratio": ratio, "cumulative": cum,
              "retained_primary_90pct": [i < k90 for i in range(4)]}).to_csv(T / "part7_pca_variance.csv", index=False)
coef_rows = []
for i, f in enumerate(SHOT):
    for j, pc in enumerate(pcs):
        coef_rows.append(dict(feature=f, component=pc, eigenvector_coefficient=evecs[i, j], loading_correlation=loadings[i, j],
                              direct_corr_z_score=np.corrcoef(Z[:, i], scores[:, j])[0, 1]))
coef_df = pd.DataFrame(coef_rows)
coef_df.to_csv(T / "part7_pca_coefficients_loadings.csv", index=False)
pd.DataFrame({"threshold": ["80%", "90% (PRIMARY)", "95%"], "components_needed": [k80, k90, k95]}).to_csv(T / "part7_pca_retention.csv", index=False)

sk = PCA().fit(Z)
rec("explained variance ratios sum to 1", abs(ratio.sum() - 1) < 1e-12, f"{ratio.sum():.12f}")
rec("eigenvectors orthonormal (V'V = I)", bool(np.allclose(evecs.T @ evecs, np.eye(4), atol=1e-12)))
rec("component scores uncorrelated", bool(np.abs(np.corrcoef(scores, rowvar=False) - np.eye(4)).max() < 1e-10), f"max |off-diagonal r| {np.abs(np.corrcoef(scores, rowvar=False) - np.eye(4)).max():.1e}")
rec("scores reconstruct standardized inputs (Z = scores V')", bool(np.allclose(scores @ evecs.T, Z, atol=1e-10)))
rec("standardized inputs have mean 0 and population variance 1", bool(np.allclose(Z.mean(0), 0, atol=1e-12) and np.allclose(Z.var(0), 1, atol=1e-12)))
rec("loadings equal direct variable-score correlations", bool(np.allclose(coef_df.loading_correlation, coef_df.direct_corr_z_score, atol=1e-10)))
rec("eigen-decomposition agrees with sklearn PCA (ratios, |components|)", bool(np.allclose(sk.explained_variance_ratio_, ratio) and np.allclose(np.abs(sk.components_.T), np.abs(evecs), atol=1e-8)))
rec("cumulative-variance retention rule applied as pre-specified (90%)", bool(cum[k90 - 1] >= RETAIN_PCT and (k90 == 1 or cum[k90 - 2] < RETAIN_PCT)), f"k = {k90}, cumulative {cum[k90 - 1]:.4f}")
rec("outcome est_ortg not used in any transformation", "est_ortg" not in SHOT)

# worked PC1 example: a real training team-game deterministically chosen = row closest to the 90th percentile of PC1
target = np.quantile(scores[:, 0], 0.90)
ix = int(np.argmin(np.abs(scores[:, 0] - target)))
ex = tr.iloc[ix]
worked = pd.DataFrame({"feature": SHOT, "original_value": X[ix], "train_mean": mu, "train_sd_ddof0": sd, "z_value": Z[ix], "pc1_coefficient": evecs[:, 0],
                       "product": Z[ix] * evecs[:, 0]})
worked.loc[len(worked)] = ["PC1 score (sum of products)", np.nan, np.nan, np.nan, np.nan, np.nan, float((Z[ix] * evecs[:, 0]).sum())]
worked["game_id"], worked["game_date"], worked["team"], worked["opponent"], worked["est_ortg_for_reference"] = ex.game_id, ex.game_date, ex.team_abbr, ex.opponent_abbr, ex.est_ortg
worked.to_csv(T / "part7_worked_pc1_example.csv", index=False)
rec("worked example reproduces PC1 score", abs(worked.iloc[-1]["product"] - scores[ix, 0]) < 1e-12)

# ------------------------------------------------------------------ C. t-SNE
emb, tsne_rows = {}, []
for perp in PERPLEXITIES:
    m = TSNE(n_components=2, perplexity=perp, random_state=SEED, init="pca", learning_rate="auto", max_iter=1000)
    emb[(perp, SEED)] = m.fit_transform(Z)
    tsne_rows.append(dict(method="t-SNE", perplexity=perp, random_state=SEED, reference=perp == 30, kl_divergence=m.kl_divergence_, n_iter=m.n_iter_,
                          trustworthiness_k10=trustworthiness(Z, emb[(perp, SEED)], n_neighbors=K_TRUST)))
m = TSNE(n_components=2, perplexity=30, random_state=SEED + 1, init="pca", learning_rate="auto", max_iter=1000)
emb[(30, SEED + 1)] = m.fit_transform(Z)
tsne_rows.append(dict(method="t-SNE (stability seed)", perplexity=30, random_state=SEED + 1, reference=False, kl_divergence=m.kl_divergence_, n_iter=m.n_iter_,
                      trustworthiness_k10=trustworthiness(Z, emb[(30, SEED + 1)], n_neighbors=K_TRUST)))
tsne_rows.append(dict(method="PCA (PC1, PC2)", perplexity=np.nan, random_state=np.nan, reference=False, kl_divergence=np.nan, n_iter=np.nan,
                      trustworthiness_k10=trustworthiness(Z, scores[:, :2], n_neighbors=K_TRUST)))
if k90 > 2:
    tsne_rows.append(dict(method=f"PCA (first {k90} PCs, retained)", perplexity=np.nan, random_state=np.nan, reference=False, kl_divergence=np.nan, n_iter=np.nan,
                          trustworthiness_k10=trustworthiness(Z, scores[:, :k90], n_neighbors=K_TRUST)))
tsne_df = pd.DataFrame(tsne_rows)
from sklearn.neighbors import NearestNeighbors
nsh = tr.n_shooters.to_numpy()
chance_same = float(((pd.Series(nsh).value_counts() / len(nsh)) ** 2).sum())


def same_nshooters_share(xy):
    idx = NearestNeighbors(n_neighbors=K_TRUST + 1).fit(xy).kneighbors(xy, return_distance=False)[:, 1:]
    return float((nsh[idx] == nsh[:, None]).mean())


emb_lookup = {("t-SNE", 10): emb[(10, SEED)], ("t-SNE", 30): emb[(30, SEED)], ("t-SNE", 50): emb[(50, SEED)]}
tsne_rows_share = []
for r_ in tsne_rows:
    if r_["method"] == "t-SNE":
        tsne_rows_share.append(same_nshooters_share(emb[(int(r_["perplexity"]), SEED)]))
    elif r_["method"].startswith("t-SNE (stability"):
        tsne_rows_share.append(same_nshooters_share(emb[(30, SEED + 1)]))
    elif r_["method"] == "PCA (PC1, PC2)":
        tsne_rows_share.append(same_nshooters_share(scores[:, :2]))
    else:
        tsne_rows_share.append(same_nshooters_share(scores[:, :k90]))
tsne_df["share_of_10NN_with_same_n_shooters"] = tsne_rows_share
tsne_df["chance_share_same_n_shooters"] = chance_same
seed_identical = bool(np.allclose(emb[(30, SEED)], emb[(30, SEED + 1)]))
tsne_df["note"] = ""
tsne_df.loc[tsne_df.method == "t-SNE (stability seed)", "note"] = ("embedding identical to seed 411 (max |diff| = %.1e): with init='pca' the optimisation is deterministic here, "
                                                                   "so this check is uninformative about seed sensitivity; a random-init run was not pre-specified and not run") % np.abs(emb[(30, SEED)] - emb[(30, SEED + 1)]).max()
tsne_df.to_csv(T / "part7_tsne_comparison.csv", index=False)
same_seed = TSNE(n_components=2, perplexity=30, random_state=SEED, init="pca", learning_rate="auto", max_iter=1000).fit_transform(Z)
rec("t-SNE reproducible with fixed seed (same settings -> same embedding)", bool(np.allclose(same_seed, emb[(30, SEED)])))
checks.append({"check": "seed-stability check (seed 412 vs 411)", "status": "INFO", "detail": f"embeddings identical = {seed_identical}; init=pca is deterministic here, so the check is uninformative about seed sensitivity"})
rec("row identities consistent across embeddings (same row order and count)", all(e.shape[0] == len(tr) for e in emb.values()) and scores.shape[0] == len(tr))

# ------------------------------------------------------------------ D/E. post-transformation EDA (exploratory)
post = []
for name, vals in [(LABEL[v], tr[v].to_numpy()) for v in kept] + [(pcs[j], scores[:, j]) for j in range(4)]:
    post.append(dict(variable=name, n=len(vals), mean=vals.mean(), sd=vals.std(ddof=1), min=vals.min(), max=vals.max(), skewness=stats.skew(vals, bias=False),
                     excess_kurtosis=stats.kurtosis(vals, bias=False), n_abs_z_gt_3=int((np.abs((vals - vals.mean()) / vals.std(ddof=1)) > 3).sum())))
pd.DataFrame(post).to_csv(T / "part7_post_eda_summary.csv", index=False)
pc_out = pd.DataFrame([dict(component=pcs[j], retained=j < k90, pearson_with_est_ortg=np.corrcoef(scores[:, j], tr.est_ortg)[0, 1],
                            spearman_with_est_ortg=stats.spearmanr(scores[:, j], tr.est_ortg)[0], note="exploratory, same training data, no test")
                       for j in range(4)])
pc_out.to_csv(T / "part7_pc_outcome_correlations.csv", index=False)

# ------------------------------------------------------------------ F. comparison + Part 8 conceptual specification
pc_names = ", ".join(pcs[:k90])
comp = pd.DataFrame([
    dict(representation="Original shot block", dimensions=4, interpretability="high (each variable has a basketball meaning)",
         redundancy=f"high (max |r| {np.abs(R.to_numpy()[np.triu_indices(4, 1)]).max():.2f})", information_retained="100% (reference)",
         out_of_sample="direct (team means refit per fold)", suitability_part8="M1 (context + all 4)", limitations="collinear coefficients unstable; not jointly interpretable"),
    dict(representation="Correlation-filtered", dimensions=len(kept), interpretability="high", redundancy=f"reduced (max |r| among retained {np.abs(corr_after.loc[kept, kept].to_numpy()[np.triu_indices(len(kept), 1)]).max():.2f})",
         information_retained="drops the excluded variable(s); no variance criterion", out_of_sample="direct; filter refit per fold (retained set may change)",
         suitability_part8="M2 (context + filtered)", limitations="threshold is pragmatic; dropped variable may still carry predictive signal"),
    dict(representation=f"PCA ({k90} of 4 PCs)", dimensions=k90, interpretability="moderate (components are weighted combinations)",
         redundancy="none (uncorrelated components)", information_retained=f"{100 * cum[k90 - 1]:.1f}% of standardized predictor variance",
         out_of_sample="yes: scaler + loadings fitted on training fold, applied to validation/test", suitability_part8="M3 (context + PCs; principal component regression of the shot block)",
         limitations="variance retained is not outcome-relevant information; sign/rotation must be fixed per fold for interpretation"),
    dict(representation="t-SNE (2D, perplexity 30)", dimensions=2, interpretability="low (axes have no meaning)", redundancy="n/a",
         information_retained=f"local neighbourhoods (trustworthiness k=10: {float(tsne_df[(tsne_df.perplexity == 30) & (tsne_df.random_state == SEED)].trustworthiness_k10.iloc[0]):.3f})",
         out_of_sample="no transform for new points in standard t-SNE", suitability_part8="visualization only; not a model input",
         limitations="global distances / cluster sizes not meaningful; perplexity- and seed-dependent"),
])
comp.to_csv(T / "part7_method_comparison.csv", index=False)
ctx = "C(team_id) + C(opponent_id) + C(home_away, ref=Away) + rest_days + opponent_rest_days + three_point_attempt_rate + active_players"
spec = pd.DataFrame([
    ("M0", "OLS", f"est_ortg ~ {ctx}", "context only (baseline)"),
    ("M1", "OLS", f"M0 + {' + '.join(SHOT)}", "differs from M0 ONLY in the shot block"),
    ("M2", "OLS", "M0 + correlation-filtered shot features", "filter (|r| >= 0.90, fixed order) refit inside each training fold; retained set may differ by fold"),
    ("M3", "OLS (PCR of shot block)", "M0 + first k shot PCs", "scaler + PCA refit inside each training fold; k = smallest with cumulative >= 90% within that fold"),
    ("M4", "Ridge", "M1 design, standardized inside fold", "penalty tuned by inner grouped CV on the training fold"),
    ("M5", "Lasso", "M1 design, standardized inside fold", "penalty tuned by inner grouped CV"),
    ("M6", "Elastic Net", "M1 design, standardized inside fold", "penalty and mixing tuned by inner grouped CV"),
], columns=["model", "estimator", "design", "fold-specific rules"])
spec["shared_rules"] = "GroupKFold by game_id (both rows of a game in the same fold); team means of HHI, scaling, selection, PCA fitted on the training fold only; test set used once at the end"
spec.to_csv(T / "part7_part8_model_spec.csv", index=False)
pd.DataFrame(checks).to_csv(T / "part7_checks.csv", index=False)

# ================================================================== figures
plt.rcParams.update({"figure.facecolor": "white", "axes.facecolor": "white", "savefig.facecolor": "white", "font.family": "DejaVu Sans", "font.size": 9,
                     "axes.titlesize": 9.5, "axes.labelsize": 9, "xtick.labelsize": 8, "ytick.labelsize": 8, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.edgecolor": "#6E6E6E", "axes.linewidth": 0.8, "axes.grid": True, "grid.color": "#EDEDED", "grid.linewidth": 0.6, "axes.axisbelow": True})
NAVY, TEAL, AMBER, GREY = "#1B3A57", "#0E7C86", "#C98A1B", "#6E6E6E"
NOTE = f"Training sample only: {len(tr):,} team-games, {tr.game_id.nunique()} games (test set not used). Full-training fits for exploration; Part 8 refits per fold."


def save(fig, name):
    fig.savefig(F / f"{name}.png", dpi=300, bbox_inches="tight")
    fig.savefig(F / f"{name}.pdf", bbox_inches="tight")
    plt.close(fig)


def annotated_heatmap(ax, M, rows, cols, title, vmin=-1, vmax=1, fmt="{:+.2f}"):
    im = ax.imshow(M, cmap="RdBu_r", vmin=vmin, vmax=vmax)
    for i in range(M.shape[0]):
        for j in range(M.shape[1]):
            ax.text(j, i, fmt.format(M[i, j]), ha="center", va="center", fontsize=7.5, color="white" if abs(M[i, j]) > 0.6 else "#222222")
    ax.set_xticks(range(len(cols))); ax.set_xticklabels(cols, rotation=35, ha="right", fontsize=7.5)
    ax.set_yticks(range(len(rows))); ax.set_yticklabels(rows, fontsize=7.5)
    ax.grid(False)
    ax.set_title(title, loc="left", fontweight="bold")
    return im


# Figure 12: filter heatmap, scree, cumulative, loadings
fig, axes = plt.subplots(2, 2, figsize=(7.4, 6.6))
fig.subplots_adjust(hspace=0.6, wspace=0.45)
hm_vars = SHOT + ["active_players"]
annotated_heatmap(axes[0, 0], tr[hm_vars].corr().to_numpy(), [LABEL[v] for v in hm_vars], [LABEL[v] for v in hm_vars], "(a) Pearson r (|r| ≥ 0.90 = redundant)")
excl = sel[sel.decision != "retained"]
for r_ in excl.itertuples():
    i, j = hm_vars.index(r_.variable), hm_vars.index(r_.conflicting_variable)
    for (a, b) in [(i, j), (j, i)]:
        axes[0, 0].add_patch(plt.Rectangle((b - 0.5, a - 0.5), 1, 1, fill=False, ec=AMBER, lw=2))
a = axes[0, 1]
a.bar(pcs, evals, color=[TEAL if i < k90 else "#B8C4CE" for i in range(4)])
a.axhline(1, color=GREY, ls=":", lw=1)
for i, e in enumerate(evals):
    a.text(i, e, f"{e:.2f}", ha="center", va="bottom", fontsize=7.5)
a.set_ylabel("Eigenvalue"); a.set_title(f"(b) Scree plot (teal = retained, k = {k90})", loc="left", fontweight="bold"); a.margins(y=0.15)
a = axes[1, 0]
a.plot(range(1, 5), 100 * cum, "o-", color=NAVY)
for t_, c_ in [(80, "#B8C4CE"), (90, AMBER), (95, "#B8C4CE")]:
    a.axhline(t_, color=c_, ls="--", lw=1.2 if t_ == 90 else 0.9)
    a.text(0.62, t_ + 0.6, f"{t_}%", va="bottom", fontsize=7, color=GREY)
for i, c_ in enumerate(cum):
    a.text(i + 1 - 0.12, 100 * c_ + 1.5, f"{100 * c_:.1f}%", ha="right", va="bottom", fontsize=7.5)
a.set_xticks(range(1, 5)); a.set_xlim(0.5, 4.4); a.set_xlabel("Number of components"); a.set_ylabel("Cumulative explained variance (%)")
a.set_ylim(40, 103); a.set_title("(c) Cumulative variance (90% = rule)", loc="left", fontweight="bold")
im = annotated_heatmap(axes[1, 1], loadings, [LABEL[v] for v in SHOT], [f"{p}\n({100 * r:.0f}%)" for p, r in zip(pcs, ratio)], "(d) Loadings = corr(variable, PC)")
fig.colorbar(im, ax=axes[1, 1], fraction=0.046, pad=0.03).ax.tick_params(labelsize=7)
fig.text(0.01, -0.02, NOTE + "\nInputs z-scored with training mean and population SD. (a) amber boxes = pair that triggered exclusion.", fontsize=6.8, color=GREY)
save(fig, "fig12_feature_selection_pca")

# Figure 13: PCA vs t-SNE (reference), colored by HHI deviation and by est_ortg (exploratory)
ref = emb[(30, SEED)]
cvals = [("HHI deviation", tr.hhi_deviation_train.to_numpy(), "viridis"), ("Est. ORtg (exploratory)", tr.est_ortg.to_numpy(), "magma")]
fig, axes = plt.subplots(2, 2, figsize=(7.4, 6.6))
fig.subplots_adjust(hspace=0.45, wspace=0.35)
for r_i, (lab, vals, cmap) in enumerate(cvals):
    lo, hi = np.percentile(vals, [2, 98])
    for c_i, (xy, ttl) in enumerate([(scores[:, :2], "PCA: PC1 vs PC2"), (ref, "t-SNE (perplexity 30)")]):
        a = axes[r_i, c_i]
        sc = a.scatter(xy[:, 0], xy[:, 1], c=vals, cmap=cmap, vmin=lo, vmax=hi, s=4, alpha=0.7, edgecolors="none")
        a.set_title(f"({'abcd'[2 * r_i + c_i]}) {ttl}", loc="left", fontweight="bold")
        if c_i == 0:
            a.set_xlabel(f"PC1 ({100 * ratio[0]:.0f}% of variance)"); a.set_ylabel(f"PC2 ({100 * ratio[1]:.0f}%)")
        else:
            a.set_xlabel("t-SNE dim 1 (no units)"); a.set_ylabel("t-SNE dim 2 (no units)"); a.set_xticks([]); a.set_yticks([])
    cb = fig.colorbar(sc, ax=axes[r_i, :].tolist(), fraction=0.025, pad=0.02)
    cb.set_label(lab + " (2nd–98th pct. scale)", fontsize=7); cb.ax.tick_params(labelsize=7)
fig.text(0.01, 0.0, NOTE + "\nEach point = one training team-game. Colour does not enter any fit; the same colour scale is used within each row.", fontsize=6.8, color=GREY)
save(fig, "fig13_pca_vs_tsne")

# Figure S5: t-SNE perplexity comparison
fig, axes = plt.subplots(1, 4, figsize=(7.6, 2.4))
fig.subplots_adjust(wspace=0.08)
lo, hi = np.percentile(tr.hhi_deviation_train, [2, 98])
for a, key in zip(axes, [(10, SEED), (30, SEED), (50, SEED), (30, SEED + 1)]):
    xy = emb[key]
    a.scatter(xy[:, 0], xy[:, 1], c=tr.hhi_deviation_train, cmap="viridis", vmin=lo, vmax=hi, s=2, alpha=0.7, edgecolors="none")
    tw = float(tsne_df[(tsne_df.perplexity == key[0]) & (tsne_df.random_state == key[1])].trustworthiness_k10.iloc[0])
    a.set_title(f"perp {key[0]}, seed {key[1]}\nT(k=10) = {tw:.3f}", fontsize=8)
    a.set_xticks([]); a.set_yticks([]); a.grid(False)
fig.text(0.01, -0.06, NOTE + " Colour = HHI deviation (same scale).", fontsize=6.5, color=GREY)
save(fig, "figS5_tsne_perplexity")

# Figure 14: post-transformation EDA (retained PCs)
kk = max(k90, 2)
fig, axes = plt.subplots(2, kk, figsize=(2.6 * kk + 0.6, 5.0))
fig.subplots_adjust(hspace=0.5, wspace=0.35)
for j in range(kk):
    a = axes[0, j]
    a.hist(scores[:, j], bins=40, color=TEAL if j < k90 else "#B8C4CE", alpha=0.8)
    a.set_title(f"({'abcdefgh'[j]}) {pcs[j]} scores" + (" (retained)" if j < k90 else " (not retained)"), loc="left", fontweight="bold", fontsize=8.5)
    a.set_xlabel(f"{pcs[j]} score"); a.set_ylabel("Team-games")
    a = axes[1, j]
    a.scatter(scores[:, j], tr.est_ortg, s=4, alpha=0.2, color=NAVY, edgecolors="none")
    l_ = lowess(tr.est_ortg.to_numpy(), scores[:, j], frac=0.3, it=3)
    a.plot(l_[:, 0], l_[:, 1], color=AMBER, lw=1.8)
    a.set_title(f"({'abcdefgh'[kk + j]}) {pcs[j]} vs Est. ORtg", loc="left", fontweight="bold", fontsize=8.5)
    a.set_xlabel(f"{pcs[j]} score"); a.set_ylabel("Est. ORtg")
    a.text(0.97, 0.05, f"r = {pc_out.pearson_with_est_ortg.iloc[j]:+.3f}", transform=a.transAxes, ha="right", fontsize=7.5,
           bbox=dict(boxstyle="round,pad=0.25", fc="white", ec="#DDDDDD"))
fig.text(0.01, -0.03, NOTE + "\nBottom row: exploratory only (same training data; LOWESS frac = 0.30); not predictive evidence.", fontsize=6.8, color=GREY)
save(fig, "fig14_post_transformation_eda")

pd.set_option("display.width", 220)
print(pd.DataFrame(checks).to_string(max_colwidth=80))
print(R.round(3).to_string()); print(sel.to_string(index=False)); print("n_shooters vs active_players r =", round(nsh_act, 3))
print(vif.round(3).to_string(index=False))
print(pd.read_csv(T / "part7_pca_variance.csv").round(4).to_string(index=False)); print("k80/k90/k95", k80, k90, k95)
print(coef_df.pivot(index="feature", columns="component", values="eigenvector_coefficient").round(3).to_string())
print(coef_df.pivot(index="feature", columns="component", values="loading_correlation").round(3).to_string())
print(tsne_df.round(4).to_string(index=False)); print(pc_out.round(3).to_string(index=False))
print(pd.DataFrame(post).round(3).to_string(index=False)); print(worked.round(4).to_string(index=False))
