"""Step 19 (Part 6) - Confirmatory data analysis on the TRAINING sample: C1 (primary), C2 (secondary), C3 (descriptive).

AI-assisted code (Claude Code, Anthropic), written under the author's direction - see the repository README (AI use and contributions).

Input : data/processed/analysis_dataset.csv, data/processed/split_assignment.csv,
        tables/part5_primary_relationship.csv, tables/part5_home_away_paired.csv (consistency checks only)
Output: tables/part6_*.csv, figures/fig9_c1_adjusted_relationship, fig10_c1_diagnostics, fig11_c2_home_away (PNG 300 DPI + PDF)

Design (fixed in the Part 6 pre-analysis record of the internal research log (not published) before results were inspected):
  C1  OLS  est_ortg ~ hhi_dev_001 + C(team_id) + C(opponent_id) + C(home_away, ref=Away) + rest_days + opponent_rest_days
      hhi_dev_001 = 100 * (HHI - team's TRAINING mean HHI)  -> coefficient = ORtg difference per +0.01 HHI deviation
      primary inference: unadjusted dyadic (shared-team) cluster-robust sandwich (Aronow, Samii & Assenova),
      t(29) heuristic reference; comparison: game_id-clustered SE. One planned sensitivity model (+ 3PA rate).
  C2  D_g = Home ORtg - Away ORtg (966 games with identified venue); classic paired t-test (reference) and
      intercept-only dyadic sandwich (primary).
  C3  descriptive check of the saved Part 5 team-mean correlation (n = 30); no test.
Test-set values are never read (rows are dropped immediately after the merge on training keys).
"""
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import statsmodels.formula.api as smf
from scipy import stats
from statsmodels.nonparametric.smoothers_lowess import lowess
from statsmodels.stats.diagnostic import het_breuschpagan
from statsmodels.stats.outliers_influence import OLSInfluence

ROOT = Path(__file__).resolve().parent.parent
T, F = ROOT / "tables", ROOT / "figures"
ALPHA, DF_DYAD = 0.05, 29
FOCAL = "hhi_dev_001"
VENUE = "C(home_away, Treatment(reference='Away'))"
F_PRIMARY = f"est_ortg ~ {FOCAL} + C(team_id) + C(opponent_id) + {VENUE} + rest_days + opponent_rest_days"
F_REDUCED = f"est_ortg ~ C(team_id) + C(opponent_id) + {VENUE} + rest_days + opponent_rest_days"
F_SENS = F_PRIMARY + " + three_point_attempt_rate"

# ------------------------------------------------------------------ training sample only
split = pd.read_csv(ROOT / "data/processed/split_assignment.csv", dtype={"game_id": str})
train_keys = split.loc[split.split == "train", ["game_id", "team_id"]]
test_ids = split.loc[split.split == "test", "game_id"]
analysis = pd.read_csv(ROOT / "data/processed/analysis_dataset.csv", dtype={"game_id": str})
tr = analysis.merge(train_keys, on=["game_id", "team_id"], how="inner").copy()
del analysis
tr["mean_team_hhi_train"] = tr.groupby("team_id").hhi.transform("mean")
tr["hhi_deviation_train"] = tr.hhi - tr.mean_team_hhi_train
tr[FOCAL] = 100 * tr.hhi_deviation_train
tr = tr.drop(columns=["mean_team_hhi", "hhi_deviation"])            # full-season centring never used
tr = tr.sort_values(["game_id", "team_id"]).reset_index(drop=True)

checks = []
rec = lambda name, ok, detail="", flag=False: checks.append({"check": name, "status": ("FLAG" if not ok else "PASS") if flag else ("PASS" if ok else "FAIL"), "detail": detail})
rec("training sample 971 games / 1942 rows / 30 teams", (tr.game_id.nunique(), len(tr), tr.team_id.nunique()) == (971, 1942, 30))
rec("no training game id in test ids (ids only)", not set(tr.game_id) & set(test_ids), f"test games {test_ids.nunique()}")
rec("training-only centring: every team mean of hhi_deviation_train = 0", bool(tr.groupby("team_id").hhi_deviation_train.mean().abs().max() < 1e-12))
p5 = pd.read_csv(T / "part5_primary_relationship.csv").set_index("quantity").value
rec("consistency with Part 5: Pearson r(hhi_deviation_train, est_ortg)", abs(tr.hhi_deviation_train.corr(tr.est_ortg) - float(p5["pearson_r"])) < 1e-12,
    f"{tr.hhi_deviation_train.corr(tr.est_ortg):.6f} vs {float(p5['pearson_r']):.6f}")
rec("HHI scaling: hhi_dev_001 = 100 * hhi_deviation_train", bool(np.allclose(tr[FOCAL], 100 * tr.hhi_deviation_train)))
rec("venue levels in C1 sample", set(tr.home_away) == {"Home", "Away", "Undetermined"}, tr.home_away.value_counts().to_dict().__str__())


# ------------------------------------------------------------------ dyadic (shared-team) sandwich
def dyadic_vcov(X, resid, a_id, b_id):
    """Unadjusted dyadic cluster-robust sandwich: M = sum_i S_i S_i' - sum_{i<j} S_ij S_ij'."""
    S = X * resid[:, None]
    bread = np.linalg.inv(X.T @ X)
    a_id, b_id = np.asarray(a_id), np.asarray(b_id)
    M = np.zeros((X.shape[1], X.shape[1]))
    for t in np.union1d(a_id, b_id):
        St = S[(a_id == t) | (b_id == t)].sum(axis=0)
        M += np.outer(St, St)
    pair = pd.Series([f"{min(a, b)}-{max(a, b)}" for a, b in zip(a_id, b_id)])
    for _, idx in pair.groupby(pair).groups.items():
        Sp = S[np.asarray(idx)].sum(axis=0)
        M -= np.outer(Sp, Sp)
    return bread @ M @ bread, pair.nunique()


def dyadic_direct_focal(X, resid, a_id, b_id, k):
    """Independent check: Var(b_k) = psi' A psi, A[r,r'] = 1 if rows r and r' share at least one team."""
    a_id, b_id = np.asarray(a_id), np.asarray(b_id)
    psi = (np.linalg.inv(X.T @ X) @ (X * resid[:, None]).T)[k]
    A = ((a_id[:, None] == a_id[None, :]) | (a_id[:, None] == b_id[None, :]) | (b_id[:, None] == a_id[None, :]) | (b_id[:, None] == b_id[None, :])).astype(float)
    return float(psi @ A @ psi), A


def infer(est, se, df):
    t = est / se
    q = stats.t.ppf(1 - ALPHA / 2, df)
    return dict(estimate=est, se=se, t=t, df=df, p_two_sided=2 * stats.t.sf(abs(t), df), ci_low=est - q * se, ci_high=est + q * se)


def fit_c1(formula, data, label):
    res = smf.ols(formula, data=data).fit()
    X, e = res.model.exog, res.resid.to_numpy()
    k = res.model.exog_names.index(FOCAL)
    V, n_pairs = dyadic_vcov(X, e, data.team_id, data.opponent_id)
    gc = smf.ols(formula, data=data).fit(cov_type="cluster", cov_kwds={"groups": pd.factorize(data.game_id)[0]}, use_t=True)
    out = {"model": label, "n_obs": int(res.nobs), "n_games": data.game_id.nunique(), "n_teams": data.team_id.nunique(), "n_unordered_pairs": n_pairs,
           "n_params": X.shape[1], "rank": int(np.linalg.matrix_rank(X)), "r2": res.rsquared, "adj_r2": res.rsquared_adj}
    rows = [dict(out, inference="dyadic shared-team (PRIMARY, unadjusted, t(29) heuristic)", **infer(res.params[FOCAL], np.sqrt(V[k, k]), DF_DYAD)),
            dict(out, inference="game_id-clustered (sensitivity; CR1 correction, t(G-1))", **infer(gc.params[FOCAL], gc.bse[FOCAL], int(gc.df_resid_inference))),
            dict(out, inference="conventional OLS (independent rows; information only)", **infer(res.params[FOCAL], res.bse[FOCAL], int(res.df_resid)))]
    return res, gc, V, k, rows


res_p, gc_p, V_p, k_p, rows_p = fit_c1(F_PRIMARY, tr, "C1 primary")
res_s, gc_s, V_s, k_s, rows_s = fit_c1(F_SENS, tr, "C1 sensitivity (+ 3PA rate)")
res_r = smf.ols(F_REDUCED, data=tr).fit()
coef = pd.DataFrame(rows_p + rows_s)
coef.to_csv(T / "part6_c1_coefficients.csv", index=False)
diag_V = np.diag(V_p)
pd.DataFrame({"term": res_p.params.index, "estimate": res_p.params.values, "dyadic_variance": diag_V,
              "se_dyadic": np.where(diag_V > 0, np.sqrt(np.clip(diag_V, 0, None)), np.nan),   # NaN (not clipped to 0) where the variance is negative
              "dyadic_variance_negative": diag_V <= 0, "se_conventional": res_p.bse.values}).to_csv(T / "part6_c1_full_estimates_primary.csv", index=False)

# verification of the dyadic implementation
X_p, e_p = res_p.model.exog, res_p.resid.to_numpy()
direct_var, A_share = dyadic_direct_focal(X_p, e_p, tr.team_id, tr.opponent_id, k_p)
rec("dyadic: aggregate formula = direct shared-team double sum (focal variance)", abs(direct_var - V_p[k_p, k_p]) / V_p[k_p, k_p] < 1e-10,
    f"aggregate {V_p[k_p, k_p]:.8e}, direct {direct_var:.8e}")
S_p = X_p * e_p[:, None]
bread = np.linalg.inv(X_p.T @ X_p)
V_full_direct = bread @ (S_p.T @ A_share @ S_p) @ bread
rec("dyadic: full covariance matrix equals direct calculation", bool(np.allclose(V_full_direct, V_p, rtol=1e-8, atol=1e-12)))
same_game = (tr.game_id.to_numpy()[:, None] == tr.game_id.to_numpy()[None, :])
cross_role = (tr.team_id.to_numpy()[:, None] == tr.opponent_id.to_numpy()[None, :])
rec("dyadic weight matrix includes all same-game pairs", bool((A_share[same_game] == 1).all()))
rec("dyadic weight matrix includes cross-role pairs (team as focal in one row, opponent in another)", bool((A_share[cross_role] == 1).all()), f"cross-role pairs {int(cross_role.sum())}")
rec("design matrix full column rank", int(np.linalg.matrix_rank(X_p)) == X_p.shape[1], f"rank {np.linalg.matrix_rank(X_p)} / columns {X_p.shape[1]}")
rec("focal dyadic variance finite and positive", bool(np.isfinite(V_p[k_p, k_p]) and V_p[k_p, k_p] > 0))
rec("dyadic covariance symmetric", bool(np.allclose(V_p, V_p.T, atol=1e-12)))
eig = np.linalg.eigvalsh((V_p + V_p.T) / 2)
rec("full dyadic covariance positive semi-definite", bool(eig.min() >= -1e-12 * eig.max()), f"min eigenvalue {eig.min():.3e}, max {eig.max():.3e}, negative eigenvalues {int((eig < -1e-12 * eig.max()).sum())}; negative diagonal variances {int((diag_V <= 0).sum())} (all fixed-effect terms: {all(('team_id' in t) or ('opponent_id' in t) for t, v in zip(res_p.model.exog_names, diag_V) if v <= 0)})", flag=True)
nonfe = [j for j, t in enumerate(res_p.model.exog_names) if "team_id" not in t and "opponent_id" not in t and t != "Intercept"]
eig_nf = np.linalg.eigvalsh(V_p[np.ix_(nonfe, nonfe)])
nf_names = [res_p.model.exog_names[j].replace("C(home_away, Treatment(reference='Away'))", "venue") for j in nonfe]
rec("all substantive (non-FE) dyadic variances positive", bool((np.diag(V_p)[nonfe] > 0).all()), "; ".join(f"{t}: {v:.4f}" for t, v in zip(nf_names, np.diag(V_p)[nonfe])))
rec("dyadic covariance block of the substantive (non-FE) coefficients positive definite", bool(eig_nf.min() > 0), f"eigenvalues {np.round(eig_nf, 4).tolist()}", flag=True)
corr_nf = V_p[np.ix_(nonfe, nonfe)] / np.sqrt(np.outer(np.diag(V_p)[nonfe], np.diag(V_p)[nonfe]))
pd.DataFrame(corr_nf, index=nf_names, columns=nf_names).to_csv(T / "part6_c1_dyadic_corr_substantive.csv")
rec("identical OLS coefficient across covariance specifications", bool(np.isclose(res_p.params[FOCAL], gc_p.params[FOCAL])))
G = tr.game_id.nunique(); n, p_ = X_p.shape
Sg = pd.DataFrame(S_p).groupby(pd.factorize(tr.game_id)[0]).sum().to_numpy()
V_game_manual = bread @ (Sg.T @ Sg) @ bread * (G / (G - 1)) * ((n - 1) / (n - p_))
rec("game-cluster SE reproduces statsmodels CR1 (G/(G-1))((n-1)/(n-k))", bool(np.isclose(np.sqrt(V_game_manual[k_p, k_p]), gc_p.bse[FOCAL])), f"df_resid_inference {gc_p.df_resid_inference}")

# effect sizes
b = res_p.params[FOCAL]
sd_dev = tr[FOCAL].std(ddof=1)
prim = coef.iloc[0]
eff = pd.DataFrame([
    ("ORtg difference per +0.01 HHI deviation (beta)", b, prim.ci_low, prim.ci_high),
    ("training SD of HHI deviation (in 0.01 units)", sd_dev, np.nan, np.nan),
    ("ORtg difference per +1 SD of HHI deviation (beta*SD)", b * sd_dev, prim.ci_low * sd_dev, prim.ci_high * sd_dev),
    ("R2 full model", res_p.rsquared, np.nan, np.nan), ("R2 context-only model (same rows, no HHI deviation)", res_r.rsquared, np.nan, np.nan),
    ("incremental R2 of HHI deviation", res_p.rsquared - res_r.rsquared, np.nan, np.nan),
    ("partial R2 of HHI deviation = (SSE_reduced - SSE_full)/SSE_reduced", (res_r.ssr - res_p.ssr) / res_r.ssr, np.nan, np.nan),
    ("residual SD of the full model (ORtg points)", np.sqrt(res_p.mse_resid), np.nan, np.nan),
], columns=["quantity", "value", "ci_low_dyadic", "ci_high_dyadic"])
eff.to_csv(T / "part6_c1_effect_sizes.csv", index=False)

# ------------------------------------------------------------------ diagnostics (C1 primary)
infl = OLSInfluence(res_p)
lev, stud, cook = infl.hat_matrix_diag, infl.resid_studentized_external, infl.cooks_distance[0]
dfb = infl.dfbetas[:, k_p]
fitted = res_p.fittedvalues.to_numpy()
bp_lm, bp_p, _, _ = het_breuschpagan(e_p, X_p)
q = pd.qcut(tr[FOCAL], 5, labels=[f"Q{i}" for i in range(1, 6)])
resid_by_q = pd.Series(e_p).groupby(q.to_numpy()).agg(["size", "mean", "std"])
rest_cat = pd.cut(tr.rest_days, [-0.5, 0.5, 1.5, 2.5, 99], labels=["0", "1", "2", "3+"])
orest_cat = pd.cut(tr.opponent_rest_days, [-0.5, 0.5, 1.5, 2.5, 99], labels=["0", "1", "2", "3+"])
resid_by_rest = pd.Series(e_p).groupby(rest_cat.to_numpy(), observed=True).agg(["size", "mean"])
resid_by_orest = pd.Series(e_p).groupby(orest_cat.to_numpy(), observed=True).agg(["size", "mean"])
pairs_e = tr.assign(e=e_p).groupby("game_id").e.apply(list)
pairs_e = np.array([v for v in pairs_e if len(v) == 2])
same_game_r = np.corrcoef(pairs_e[:, 0], pairs_e[:, 1])[0, 1]
names = res_p.model.exog_names


def vif(col):
    j = names.index(col)
    others = np.delete(X_p, j, axis=1)
    beta = np.linalg.lstsq(others, X_p[:, j], rcond=None)[0]
    r = X_p[:, j] - others @ beta
    r2 = 1 - r.var() / X_p[:, j].var()
    return 1 / (1 - r2), r2


vifs = pd.DataFrame([dict(variable=c, vif_given_all_other_columns_incl_FE=vif(c)[0], r2_on_others=vif(c)[1]) for c in [FOCAL, "rest_days", "opponent_rest_days"]])
X_sens, names_s = res_s.model.exog, res_s.model.exog_names
j3 = names_s.index("three_point_attempt_rate")
oth = np.delete(X_sens, j3, axis=1)
r3 = X_sens[:, j3] - oth @ np.linalg.lstsq(oth, X_sens[:, j3], rcond=None)[0]
vifs.loc[len(vifs)] = dict(variable="three_point_attempt_rate (sensitivity model)", vif_given_all_other_columns_incl_FE=1 / (r3.var() / X_sens[:, j3].var()), r2_on_others=1 - r3.var() / X_sens[:, j3].var())
cond_raw = np.linalg.cond(X_p)
Xs = X_p.copy()
for c in [FOCAL, "rest_days", "opponent_rest_days"]:
    jj = names.index(c); Xs[:, jj] = (Xs[:, jj] - Xs[:, jj].mean()) / Xs[:, jj].std()
cond_std = np.linalg.cond(Xs)
vifs.to_csv(T / "part6_c1_vif.csv", index=False)

thr = dict(leverage=2 * p_ / n, cook=4 / n, dfbetas=2 / np.sqrt(n))
top_infl = tr.assign(dfbetas_focal=dfb, cooks=cook, leverage=lev, stud_resid=stud).reindex(np.argsort(-np.abs(dfb))[:5])[
    ["game_date", "team_abbr", "opponent_abbr", "home_away", FOCAL, "est_ortg", "dfbetas_focal", "cooks", "leverage", "stud_resid"]]
top_infl.to_csv(T / "part6_c1_top_influence.csv", index=False)

lofo = []
for t in sorted(tr.team_id.unique()):
    sub = tr[(tr.team_id != t) & (tr.opponent_id != t)]
    r_ = smf.ols(F_PRIMARY, data=sub).fit()
    kk = r_.model.exog_names.index(FOCAL)
    Vs_, _ = dyadic_vcov(r_.model.exog, r_.resid.to_numpy(), sub.team_id, sub.opponent_id)
    lofo.append(dict(excluded_team=tr.loc[tr.team_id == t, "team_abbr"].iloc[0], n_obs=int(r_.nobs), beta=r_.params[FOCAL],
                     se_dyadic=np.sqrt(Vs_[kk, kk]) if Vs_[kk, kk] > 0 else np.nan, dyadic_var_focal=Vs_[kk, kk]))
lofo = pd.DataFrame(lofo)
lofo.to_csv(T / "part6_c1_leave_one_franchise_out.csv", index=False)

resid_skew, resid_kurt = stats.skew(e_p, bias=False), stats.kurtosis(e_p, bias=False)
diag = pd.DataFrame([
    dict(assumption="Linearity / functional form of HHI deviation", how="Residuals vs fitted (LOWESS), added-variable plot (FWL) with LOWESS, residuals vs HHI deviation",
         evidence="LOWESS of residuals vs fitted and vs HHI deviation stays close to 0 in the bulk; added-variable cloud has no visible slope; curvature only in sparse tails (see Figures 9-10)",
         implication="A linear term is an adequate summary of the (near-zero) conditional association in the bulk; tail behaviour rests on few games", action="None; no transformation added (not pre-specified)"),
    dict(assumption="Numeric coding of rest days", how="Mean residual by rest category 0/1/2/3+ (team and opponent)",
         evidence="team rest: " + ", ".join(f"{i}: {r['mean']:+.2f} (n={int(r['size'])})" for i, r in resid_by_rest.iterrows()) + "; opponent rest: " + ", ".join(f"{i}: {r['mean']:+.2f} (n={int(r['size'])})" for i, r in resid_by_orest.iterrows()),
         implication="No systematic residual pattern by rest group large relative to residual SD", action="Numeric coding kept as pre-specified"),
    dict(assumption="Homoscedasticity", how="Scale-location plot; residual SD by HHI-deviation quintile; Breusch-Pagan LM (assumes independent rows; information only)",
         evidence="residual SD by quintile: " + ", ".join(f"{i}: {r['std']:.1f}" for i, r in resid_by_q.iterrows()) + f"; Breusch-Pagan LM = {bp_lm:.1f} (nominal p = {bp_p:.3g}, not definitive for clustered rows)",
         implication="Residual variance is not constant (larger spread for strongly negative HHI deviation, as in Part 5); conventional OLS SEs are unreliable",
         action="Inference uses cluster-robust (dyadic) sandwich, which is also heteroskedasticity-robust; it fixes SEs but does not make OLS efficient or change the point estimate"),
    dict(assumption="Residual distribution", how="Histogram and Q-Q plot of externally studentized residuals; skewness and excess kurtosis",
         evidence=f"skewness {resid_skew:+.3f}, excess kurtosis {resid_kurt:+.3f}; Q-Q close to the reference line, no heavy tails", implication="With n = 1942 the coefficient's sampling distribution is not driven by residual normality; heavy tails mainly matter for influence",
         action="None; Shapiro-Wilk not used as an acceptance rule"),
    dict(assumption="Independence", how="Structural review + correlation of the two residuals of the same game",
         evidence=f"two rows per game; 30 teams recur as focal team and opponent; repeated match-ups; same-game residual correlation r = {same_game_r:+.3f} (971 games)",
         implication="Rows are not independent (same game, same teams)", action="Primary inference: dyadic shared-team sandwich with t(29) heuristic reference; game-cluster SE as comparison; Durbin-Watson not used"),
    dict(assumption="Multicollinearity / identification", how="Design rank; VIF of continuous predictors given all other columns incl. fixed effects; condition numbers",
         evidence=f"rank {np.linalg.matrix_rank(X_p)} = {X_p.shape[1]} columns; VIF hhi_dev_001 {vifs.iloc[0, 1]:.2f}, rest {vifs.iloc[1, 1]:.2f}, opponent rest {vifs.iloc[2, 1]:.2f}, 3PA (sensitivity) {vifs.iloc[3, 1]:.2f}; condition number raw {cond_raw:.0f}, after standardising continuous columns {cond_std:.0f}",
         implication="The focal coefficient is identified and not inflated by collinearity; condition number mostly reflects dummy coding/scales", action="None; dummy VIFs not interpreted"),
    dict(assumption="Influential observations", how="Leverage, externally studentized residuals, Cook's distance, DFBETAS of the focal coefficient, leave-one-franchise-out (LOFO)",
         evidence=f"leverage > 2p/n ({thr['leverage']:.3f}): {int((lev > thr['leverage']).sum())}; |studentized| > 3: {int((np.abs(stud) > 3).sum())}; Cook > 4/n: {int((cook > thr['cook']).sum())} (max {cook.max():.4f}); |DFBETAS_focal| > 2/sqrt(n): {int((np.abs(dfb) > thr['dfbetas']).sum())} (max {np.abs(dfb).max():.3f}); LOFO beta range {lofo.beta.min():+.4f} to {lofo.beta.max():+.4f}",
         implication="No single game or franchise determines the focal estimate", action="No observation removed"),
    dict(assumption="Exogeneity (cannot be tested with residuals)", how="Design reasoning",
         evidence="HHI deviation and ORtg come from the same game: game state, score margin, lineups, injuries and foul trouble can shape both; FGA enters both HHI shares and estimated possessions",
         implication="Coefficient is a same-game conditional association, not a causal effect", action="Stated as a limitation; no causal language"),
])
diag.to_csv(T / "part6_c1_diagnostics.csv", index=False)

# ------------------------------------------------------------------ C2: Home vs Away
ven = tr[tr.home_away.isin(["Home", "Away"])]
cnt = ven.groupby("game_id").home_away.agg(lambda s: tuple(sorted(s)))
good = cnt[cnt == ("Away", "Home")].index
wide = ven[ven.game_id.isin(good)].pivot(index="game_id", columns="home_away", values=["est_ortg", "team_id"])
D = (wide["est_ortg"]["Home"] - wide["est_ortg"]["Away"]).to_numpy()
home_ids, away_ids = wide["team_id"]["Home"].astype(int).to_numpy(), wide["team_id"]["Away"].astype(int).to_numpy()
n_und = int(tr.loc[tr.home_away == "Undetermined", "game_id"].nunique())
rec("C2 pairing: every venue-identified training game has exactly one Home and one Away row", len(good) == ven.game_id.nunique() == 966, f"{len(good)} pairs")
rec("C2 reproduces the Part 5 mean Home-Away difference", abs(D.mean() - float(pd.read_csv(T / "part5_home_away_paired.csv").set_index("quantity").value["mean(Home - Away) ORtg"])) < 1e-9, f"{D.mean():.6f}")
tt = stats.ttest_rel(wide["est_ortg"]["Home"], wide["est_ortg"]["Away"])
ci_t = tt.confidence_interval(0.95)
Xc, ec = np.ones((len(D), 1)), D - D.mean()
Vc, n_pairs_c = dyadic_vcov(Xc, ec, home_ids, away_ids)
direct_c, _ = dyadic_direct_focal(Xc, ec, home_ids, away_ids, 0)
rec("C2 dyadic: aggregate = direct shared-team double sum", abs(direct_c - Vc[0, 0]) / Vc[0, 0] < 1e-10)
dy = infer(D.mean(), np.sqrt(Vc[0, 0]), DF_DYAD)
skewD, kurtD = stats.skew(D, bias=False), stats.kurtosis(D, bias=False)
trim5 = stats.trim_mean(D, 0.05)
wilcoxon_triggered = abs(skewD) > 1 or abs(D.mean() - trim5) > 0.5 * dy["se"]
c2 = pd.DataFrame([
    ("complete Home/Away pairs (games)", len(D)), ("excluded games with Undetermined venue", n_und), ("distinct unordered team pairs", n_pairs_c),
    ("mean Home ORtg", wide["est_ortg"]["Home"].mean()), ("mean Away ORtg", wide["est_ortg"]["Away"].mean()),
    ("mean paired difference D", D.mean()), ("median D", np.median(D)), ("SD of D", D.std(ddof=1)), ("5% trimmed mean of D", trim5),
    ("skewness of D", skewD), ("excess kurtosis of D", kurtD), *[(f"quantile {qq}", np.quantile(D, qq)) for qq in [0, .05, .25, .5, .75, .95, 1]],
    ("share of games with D > 0", (D > 0).mean()),
    ("paired t-test (reference): t", tt.statistic), ("paired t-test: df", tt.df), ("paired t-test: two-sided p", tt.pvalue),
    ("paired t-test: 95% CI low", ci_t.low), ("paired t-test: 95% CI high", ci_t.high),
    ("dyadic (PRIMARY): SE", dy["se"]), ("dyadic: t", dy["t"]), ("dyadic: reference df (heuristic)", DF_DYAD), ("dyadic: two-sided p", dy["p_two_sided"]),
    ("dyadic: 95% CI low", dy["ci_low"]), ("dyadic: 95% CI high", dy["ci_high"]),
    ("independent-row SE for comparison (SD/sqrt(n))", D.std(ddof=1) / np.sqrt(len(D))),
    ("Cohen's dz = mean(D)/SD(D) (descriptive)", D.mean() / D.std(ddof=1)),
    ("Wilcoxon pre-specified trigger met (|skew|>1 or |mean - 5% trimmed mean| > 0.5 SE)", bool(wilcoxon_triggered)),
], columns=["quantity", "value"])
c2.to_csv(T / "part6_c2_home_away.csv", index=False)
pd.DataFrame([
    dict(assumption="Correct pairing", how="exactly one Home and one Away row per game_id", evidence=f"{len(D)} complete pairs; {n_und} Undetermined games excluded", implication="paired structure valid", action="none"),
    dict(assumption="Continuous paired differences", how="D_g = Home ORtg - Away ORtg", evidence=f"{len(np.unique(np.round(D, 6)))} distinct values among {len(D)}", implication="continuous", action="none"),
    dict(assumption="Distribution of D (not of the two margins)", how="histogram, Q-Q plot, skewness, kurtosis, trimmed mean", evidence=f"skewness {skewD:+.3f}, excess kurtosis {kurtD:+.3f}; mean {D.mean():+.2f} vs 5% trimmed mean {trim5:+.2f}",
         implication="approximately symmetric, close to normal; with 966 games the t reference for the mean is reasonable", action="Wilcoxon not triggered by the pre-specified rule" if not wilcoxon_triggered else "Wilcoxon triggered (see table)"),
    dict(assumption="Extreme / influential differences", how="quantiles and trimmed mean", evidence=f"min {D.min():+.1f}, max {D.max():+.1f}; trimmed mean close to the mean", implication="no small set of games drives the mean", action="none"),
    dict(assumption="Independence of games", how="structural review", evidence="the same franchises recur across games and match-ups repeat", implication="classic paired t-test treats games as independent; its SE may be too small or too large",
         action="dyadic shared-team sandwich used as the principal inference"),
]).to_csv(T / "part6_c2_assumptions.csv", index=False)

# ------------------------------------------------------------------ C3: descriptive check of Part 5 team-level result
tm = tr.groupby("team_id")[["hhi", "est_ortg"]].mean()
r_between = tm.hhi.corr(tm.est_ortg)
rec("C3 team-mean correlation equals the saved Part 5 value", abs(r_between - float(p5["POST-EDA between-team Pearson r (team mean HHI vs team mean ORtg, n = 30 teams)"])) < 1e-12, f"{r_between:.6f}")
pd.DataFrame([("n team means", len(tm)), ("Pearson r team-mean HHI vs team-mean ORtg (Part 5, post-EDA)", r_between),
              ("Spearman rho (Part 5)", tm.hhi.corr(tm.est_ortg, method="spearman")), ("within-team association (C1 beta per +0.01)", b),
              ("SD of team-mean HHI (between)", tm.hhi.std(ddof=1)), ("SD of within-team HHI deviation", tr.hhi_deviation_train.std(ddof=1))],
             columns=["quantity", "value"]).to_csv(T / "part6_c3_summary.csv", index=False)
rec("focal dyadic SE stable when one franchise is left out (all positive)", bool((lofo.dyadic_var_focal > 0).all()),
    f"LOFO dyadic SE range {lofo.se_dyadic.min():.4f}-{lofo.se_dyadic.max():.4f} (full sample {np.sqrt(V_p[k_p, k_p]):.4f})")
pd.DataFrame(checks).to_csv(T / "part6_checks.csv", index=False)

# ================================================================== figures
plt.rcParams.update({"figure.facecolor": "white", "axes.facecolor": "white", "savefig.facecolor": "white", "font.family": "DejaVu Sans", "font.size": 9,
                     "axes.titlesize": 9.5, "axes.labelsize": 9, "xtick.labelsize": 8, "ytick.labelsize": 8, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.edgecolor": "#6E6E6E", "axes.linewidth": 0.8, "axes.grid": True, "grid.color": "#EDEDED", "grid.linewidth": 0.6, "axes.axisbelow": True})
NAVY, TEAL, AMBER, GREY, RED = "#1B3A57", "#0E7C86", "#C98A1B", "#6E6E6E", "#B3261E"
NOTE = f"Training sample only: {n:,} team-games, {G} games, 30 teams (test set not used)."


def save(fig, name):
    fig.savefig(F / f"{name}.png", dpi=300, bbox_inches="tight")
    fig.savefig(F / f"{name}.pdf", bbox_inches="tight")
    plt.close(fig)


# Figure 9: added-variable plot + coefficient comparison
others_cols = [j for j in range(p_) if j != k_p]
Xo = X_p[:, others_cols]
y = tr.est_ortg.to_numpy()
ry = y - Xo @ np.linalg.lstsq(Xo, y, rcond=None)[0]
rx = X_p[:, k_p] - Xo @ np.linalg.lstsq(Xo, X_p[:, k_p], rcond=None)[0]
fig, axes = plt.subplots(1, 2, figsize=(7.4, 3.6), gridspec_kw={"width_ratios": [1.35, 1]})
fig.subplots_adjust(wspace=0.38)
ax = axes[0]
ax.scatter(rx, ry, s=5, alpha=0.2, color=NAVY, edgecolors="none")
gx = np.linspace(rx.min(), rx.max(), 50)
ax.plot(gx, b * gx, color=AMBER, lw=1.6, label=f"OLS slope β = {b:+.3f}")
lwv = lowess(ry, rx, frac=0.30, it=3)
ax.plot(lwv[:, 0], lwv[:, 1], color=TEAL, lw=1.8, label="LOWESS (frac = 0.30)")
ax.axhline(0, color=GREY, lw=0.8, ls=":")
ax.set_xlabel("HHI deviation (×100), residualised on controls")
ax.set_ylabel("Est. ORtg, residualised on controls")
ax.set_title("(a) Added-variable plot (C1 primary)", loc="left", fontweight="bold")
ax.legend(fontsize=7, frameon=False, loc="upper left")
ax2 = axes[1]
labels = ["Primary", "+ 3PA rate"]
for i, (rows, lab) in enumerate([(rows_p, labels[0]), (rows_s, labels[1])]):
    d, g = rows[0], rows[1]
    ax2.errorbar(d["estimate"], i + 0.12, xerr=[[d["estimate"] - d["ci_low"]], [d["ci_high"] - d["estimate"]]], fmt="o", color=NAVY, capsize=3, lw=1.8)
    ax2.errorbar(g["estimate"], i - 0.12, xerr=[[g["estimate"] - g["ci_low"]], [g["ci_high"] - g["estimate"]]], fmt="s", color=GREY, capsize=3, lw=1.1, markersize=4)
ax2.axvline(0, color=GREY, lw=1, ls=":")
ax2.set_yticks([0, 1]); ax2.set_yticklabels(labels)
ax2.set_ylim(-0.6, 2.1)
ax2.set_xlabel("ORtg difference per +0.01 HHI deviation")
ax2.set_title("(b) β with 95% CIs", loc="left", fontweight="bold")
ax2.plot([], [], "o-", color=NAVY, label="dyadic shared-team, t(29)")
ax2.plot([], [], "s-", color=GREY, label="game-clustered, t(970)")
ax2.legend(fontsize=6.8, frameon=False, loc="upper center", ncol=1)
ax2.grid(axis="y", visible=False)
fig.text(0.01, -0.06, NOTE + "\nControls: team FE, opponent FE, venue, rest, opponent rest. Panel (a) shows no uncertainty band.", fontsize=6.8, color=GREY)
save(fig, "fig9_c1_adjusted_relationship")

# Figure 10: diagnostics
fig, axes = plt.subplots(2, 3, figsize=(7.8, 5.6))
fig.subplots_adjust(hspace=0.55, wspace=0.45)
a = axes[0, 0]; a.scatter(fitted, e_p, s=4, alpha=0.2, color=NAVY, edgecolors="none"); l = lowess(e_p, fitted, frac=0.3); a.plot(l[:, 0], l[:, 1], color=TEAL, lw=1.8)
a.axhline(0, color=GREY, lw=0.8, ls=":"); a.set_xlabel("Fitted Est. ORtg"); a.set_ylabel("Residual"); a.set_title("(a) Residuals vs fitted", loc="left", fontweight="bold")
a = axes[0, 1]; sl = np.sqrt(np.abs(stud)); a.scatter(fitted, sl, s=4, alpha=0.2, color=NAVY, edgecolors="none"); l = lowess(sl, fitted, frac=0.3); a.plot(l[:, 0], l[:, 1], color=TEAL, lw=1.8)
a.set_xlabel("Fitted Est. ORtg"); a.set_ylabel("√|studentized residual|"); a.set_title("(b) Scale-location", loc="left", fontweight="bold")
a = axes[0, 2]; (osm, osr), (sl_, ic_, _) = stats.probplot(stud, dist="norm"); a.scatter(osm, osr, s=4, alpha=0.4, color=NAVY, edgecolors="none"); a.plot(osm, sl_ * osm + ic_, color=AMBER, lw=1.2)
a.set_xlabel("Normal quantiles"); a.set_ylabel("Studentized residuals"); a.set_title("(c) Normal Q-Q", loc="left", fontweight="bold")
a = axes[1, 0]; a.scatter(tr[FOCAL], e_p, s=4, alpha=0.2, color=NAVY, edgecolors="none"); l = lowess(e_p, tr[FOCAL].to_numpy(), frac=0.3); a.plot(l[:, 0], l[:, 1], color=TEAL, lw=1.8)
a.axhline(0, color=GREY, lw=0.8, ls=":"); a.set_xlabel("HHI deviation (×100)"); a.set_ylabel("Residual"); a.set_title("(d) Resid. vs HHI dev.", loc="left", fontweight="bold")
a = axes[1, 1]; a.scatter(lev, stud, s=4 + 400 * cook, alpha=0.3, color=NAVY, edgecolors="none"); a.axvline(thr["leverage"], color=GREY, ls=":", lw=1); a.axhline(3, color=GREY, ls=":", lw=1); a.axhline(-3, color=GREY, ls=":", lw=1)
a.set_xlabel("Leverage"); a.set_ylabel("Studentized residual"); a.set_title("(e) Influence", loc="left", fontweight="bold")
a = axes[1, 2]; ls_ = lofo.sort_values("beta").reset_index(drop=True)
a.axvspan(prim.ci_low, prim.ci_high, color=TEAL, alpha=0.12, label="full-model dyadic 95% CI")
a.plot(ls_.beta, range(len(ls_)), "o", color=NAVY, markersize=3); a.axvline(b, color=TEAL, lw=1.2); a.axvline(0, color=GREY, ls=":", lw=1)
a.set_yticks([0, len(ls_) - 1]); a.set_yticklabels([f"without {ls_.excluded_team.iloc[0]}", f"without {ls_.excluded_team.iloc[-1]}"], fontsize=6.5)
a.set_xlabel("β without one franchise"); a.set_title("(f) Leave-one-team-out", loc="left", fontweight="bold"); a.grid(axis="y", visible=False)
fig.text(0.01, -0.03, NOTE + " C1 primary model; LOWESS frac = 0.30.\n(e) marker size ∝ Cook's distance; dotted lines: leverage 2p/n and |studentized residual| = 3. (f) shaded band = full-model dyadic 95% CI; solid line = full-model β.", fontsize=6.8, color=GREY)
save(fig, "fig10_c1_diagnostics")

# Figure 11: C2 paired differences
fig, axes = plt.subplots(1, 2, figsize=(7.2, 3.3))
fig.subplots_adjust(wspace=0.3)
a = axes[0]
a.hist(D, bins=35, color=NAVY, alpha=0.65)
a.axvline(0, color=GREY, ls=":", lw=1.2, label="0 (no difference)")
a.axvspan(dy["ci_low"], dy["ci_high"], color=AMBER, alpha=0.25, label="dyadic 95% CI of the mean")
a.axvline(D.mean(), color=AMBER, lw=1.6, label=f"mean D = {D.mean():+.2f}")
a.set_xlabel("D = Home ORtg − Away ORtg (same game)"); a.set_ylabel("Games")
a.set_title(f"(a) Paired differences (n = {len(D)} games)", loc="left", fontweight="bold"); a.legend(fontsize=6.8, frameon=False, loc="upper right")
a = axes[1]; (osm, osr), (sl_, ic_, _) = stats.probplot(D, dist="norm"); a.scatter(osm, osr, s=5, alpha=0.5, color=NAVY, edgecolors="none"); a.plot(osm, sl_ * osm + ic_, color=AMBER, lw=1.2)
a.set_xlabel("Normal quantiles"); a.set_ylabel("D (ORtg points)"); a.set_title("(b) Normal Q-Q of D", loc="left", fontweight="bold")
fig.text(0.01, -0.06, f"Training games with an identified home team ({n_und} Undetermined games excluded). CI: intercept-only OLS with dyadic shared-team sandwich, t(29).", fontsize=6.8, color=GREY)
save(fig, "fig11_c2_home_away")

pd.set_option("display.width", 220)
print(pd.DataFrame(checks).to_string(max_colwidth=70))
print(coef[["model", "inference", "estimate", "se", "t", "df", "p_two_sided", "ci_low", "ci_high", "r2", "adj_r2", "n_unordered_pairs"]].round(5).to_string(index=False))
print(eff.round(5).to_string(index=False))
print(c2.to_string(index=False))
print(vifs.round(3).to_string(index=False)); print("cond", round(cond_raw), round(cond_std))
print(diag[["assumption", "evidence"]].to_string(max_colwidth=200))
print(lofo.sort_values("beta").iloc[[0, -1]].to_string(index=False))
print(top_infl.round(3).to_string(index=False))
