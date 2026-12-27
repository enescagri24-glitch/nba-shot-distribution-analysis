"""Step 18 (Part 5) - Preliminary feature assessment and confirmatory-analysis candidates (documentation as code).

AI-assisted code (Claude Code, Anthropic), written under the author's direction - see the repository README (AI use and contributions).

Input : tables/part5_outcome_correlations.csv, part5_predictor_pairs.csv, part5_primary_relationship.csv,
        part5_context_groups.csv, part5_home_away_paired.csv, part5_coupling_sensitivity.csv, part5_hhi_dev_quintiles.csv
Output: tables/part5_feature_assessment.csv, tables/part5_confirmatory_candidates.csv

All roles are PROPOSALS (no final feature selection). Every choice informed by the training-sample EDA is an
EXPLORATORY selection with respect to later hypothesis tests on the same training data. No test is run here.
"""
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
T = ROOT / "tables"
oc = pd.read_csv(T / "part5_outcome_correlations.csv").set_index("variable")
pairs = pd.read_csv(T / "part5_predictor_pairs.csv")
prim = pd.read_csv(T / "part5_primary_relationship.csv").set_index("quantity").value
ctx = pd.read_csv(T / "part5_context_groups.csv")
paired = pd.read_csv(T / "part5_home_away_paired.csv").set_index("quantity").value
coup = pd.read_csv(T / "part5_coupling_sensitivity.csv").set_index("pair")
quint = pd.read_csv(T / "part5_hhi_dev_quintiles.csv")


def r(v):
    return round(float(oc.loc[v, "pearson_r"]), 3), round(float(oc.loc[v, "spearman_rho"]), 3)


def top_pairs(v, k=3):
    sub = pairs[(pairs.var_a == v) | (pairs.var_b == v)].copy()
    sub["other"] = [b if a == v else a for a, b in zip(sub.var_a, sub.var_b)]
    sub = sub.sort_values("max_abs", ascending=False).head(k)
    return "; ".join(f"{o} r={p:+.2f}" for o, p in zip(sub.other, sub.pearson_r))


g = lambda var, lev, col="mean": float(ctx[(ctx.variable == var) & (ctx.level.astype(str) == str(lev))][col].iloc[0])
between_r = float(prim["POST-EDA between-team Pearson r (team mean HHI vs team mean ORtg, n = 30 teams)"])
rows = []
add = lambda **k: rows.append(k)

p, s = r("hhi_deviation_train")
add(variable_name="hhi_deviation_train", research_purpose="Primary explanatory variable of RQ1 (within-team deviation from the team's training-sample mean HHI)",
    pearson_with_outcome=p, spearman_with_outcome=s,
    relationship_shape=f"Flat in the bulk of the data (quintile means {quint.ortg_mean.min():.1f}-{quint.ortg_mean.max():.1f}); LOWESS bends upward only in the sparse tails (n={int(prim['n_dev<-0.04'])} below -0.04, n={int(prim['n_dev>0.04'])} above 0.04); ORtg spread is larger in the lowest quintile (SD {quint.ortg_sd.iloc[0]:.1f} vs {quint.ortg_sd.iloc[-1]:.1f} in Q5)",
    potential_multicollinearity=top_pairs("hhi_deviation_train") + "; perfectly collinear with HHI once team fixed effects are in the model",
    mathematical_overlap="None with the outcome formula", leakage_risk="Low for leakage; same-game variable (endogeneity / reverse causality possible); centring must be refit within each training fold",
    interpretation="Pooled and within-team correlations are practically zero; team-specific correlations range widely (see Figure 4d) but are noisy (SE about 0.12 per team)",
    recommended_role="Primary explanatory variable",
    scientific_justification="Pre-registered RQ1 variable; kept regardless of its marginal correlation. A near-zero association is itself an answer to RQ1 that must be tested and reported.")
p, s = r("hhi")
add(variable_name="hhi", research_purpose="Raw concentration (contains between-team AND within-team information)", pearson_with_outcome=p, spearman_with_outcome=s,
    relationship_shape="Weak positive, roughly linear in the bulk", potential_multicollinearity=top_pairs("hhi"),
    mathematical_overlap="None with the outcome; HHI = HHI deviation + team mean (identity)", leakage_risk="Same-game variable",
    interpretation=f"Its weak positive correlation appears to come from the between-team component (POST-EDA: team means r = {between_r:.2f}, n = 30), not from within-team deviations",
    recommended_role="Alternative specification",
    scientific_justification="Use only in a model without team fixed effects or decomposed as deviation + team mean (within-between / Mundlak-type); never together with HHI deviation and team fixed effects.")
for v, lab in [("top1_fga_share", "Top-1 share"), ("top2_fga_share", "Top-2 share")]:
    p, s = r(v)
    add(variable_name=v, research_purpose=f"Alternative concentration measure ({lab})", pearson_with_outcome=p, spearman_with_outcome=s,
        relationship_shape="Weak positive, roughly linear", potential_multicollinearity=top_pairs(v),
        mathematical_overlap="Bounded jointly with HHI: top1^2 <= HHI <= top1; top1 <= top2 <= 2*top1", leakage_risk="Same-game variable",
        interpretation="Carries largely the same information as HHI (|r| 0.86-0.93)", recommended_role="Candidate for feature selection",
        scientific_justification="Useful for RQ2 (does any shot-distribution metric add predictive value?) under regularisation/feature selection; too collinear with HHI to be interpreted side by side in an OLS model.")
p, s = r("n_shooters")
add(variable_name="n_shooters", research_purpose="Breadth of the shooting rotation", pearson_with_outcome=p, spearman_with_outcome=s,
    relationship_shape="Discrete (6-15); group medians rise slightly at the high end where groups are small", potential_multicollinearity=top_pairs("n_shooters"),
    mathematical_overlap="HHI >= 1 / n_shooters; n_shooters <= active_players", leakage_risk="Same-game; blowouts / garbage time raise it",
    interpretation="Partly a game-flow marker (rotation widens in decided games)", recommended_role="Candidate for feature selection",
    scientific_justification="Shot-distribution metric for RQ2 models; interpret cautiously because of game-state endogeneity.")
p, s = r("active_players")
add(variable_name="active_players", research_purpose="Rotation size", pearson_with_outcome=p, spearman_with_outcome=s,
    relationship_shape="Discrete (6-15); weak positive", potential_multicollinearity=top_pairs("active_players"),
    mathematical_overlap="n_shooters <= active_players", leakage_risk="Same-game; driven by blowouts, injuries, overtime",
    interpretation="Overlaps strongly with n_shooters (r = 0.84)", recommended_role="Candidate for feature selection",
    scientific_justification="Keep at most one of n_shooters / active_players in an interpretable model; let regularisation decide in RQ2.")
p, s = r("three_point_attempt_rate")
add(variable_name="three_point_attempt_rate", research_purpose="Playing-style control (shot selection)", pearson_with_outcome=p, spearman_with_outcome=s,
    relationship_shape="Weak positive, close to linear", potential_multicollinearity=top_pairs("three_point_attempt_rate"),
    mathematical_overlap="FGA appears in its denominator and in the outcome's possessions only through scale", leakage_risk="Low-moderate (attempt mix, not makes); same-game",
    interpretation="Low collinearity with shot-distribution measures (|r| < 0.1)", recommended_role="Core control candidate",
    scientific_justification="Plausible confounder of the distribution-efficiency relation (style shapes who shoots and how efficient shots are); retained independently of its weak marginal correlation.")
for v, lab in [("rest_days", "Rest days"), ("opponent_rest_days", "Opponent rest days")]:
    p, s = r(v)
    add(variable_name=v, research_purpose=f"Pre-game context ({lab})", pearson_with_outcome=p, spearman_with_outcome=s,
        relationship_shape="No clear trend across 0 / 1 / 2 / 3+ groups; distribution highly skewed (few 7-8 day breaks)",
        potential_multicollinearity=top_pairs(v) + " (Pearson inflated by shared calendar breaks; Spearman much lower)",
        mathematical_overlap="None", leakage_risk="None (known before the game)",
        interpretation="Marginal association negligible in this sample", recommended_role="Core control candidate",
        scientific_justification="Pre-specified pre-game control; not removed for low marginal correlation (confounder logic). Coding (numeric vs 0/1/2/3+) still to be decided before modelling.")
add(variable_name="home_away", research_purpose="Venue context (categorical)", pearson_with_outcome=None, spearman_with_outcome=None,
    relationship_shape=f"Home mean {g('home_away', 'Home'):.2f} vs Away {g('home_away', 'Away'):.2f}; within-game Home-Away difference mean {float(paired['mean(Home - Away) ORtg']):+.2f} (SD {float(paired['SD of differences']):.1f}, {int(paired['games with identified home team'])} games)",
    potential_multicollinearity="None notable", mathematical_overlap="None", leakage_risk="None (pre-game)",
    interpretation="Small descriptive home edge; Undetermined has only 10 training rows", recommended_role="Core control candidate",
    scientific_justification="Standard pre-game control; Undetermined handling (separate level vs exclusion) to be fixed before modelling.")
add(variable_name="is_overtime", research_purpose="In-game event (categorical)", pearson_with_outcome=None, spearman_with_outcome=None,
    relationship_shape=f"OT mean {g('is_overtime', 1):.2f} (n={int(g('is_overtime', 1, 'n'))}) vs regulation {g('is_overtime', 0):.2f}; smaller spread in OT games",
    potential_multicollinearity="Linked to active players / possessions", mathematical_overlap="Possessions count grows with game length; ORtg is per 100 possessions",
    leakage_risk="Outcome-dependent event (a game reaches OT only if tied): conditioning on it may introduce selection/endogeneity bias",
    interpretation="Not a pre-game variable; no causal reading", recommended_role="Alternative specification",
    scientific_justification="Fit models with and without the overtime indicator; do not treat it as an ordinary confounder.")
add(variable_name="team_abbr / opponent_abbr", research_purpose="Team and opponent fixed effects (categorical, 30 levels each)", pearson_with_outcome=None, spearman_with_outcome=None,
    relationship_shape="Not assessed as a single association", potential_multicollinearity="Team dummies absorb team means (incl. the team mean of HHI)",
    mathematical_overlap="None", leakage_risk="None", interpretation="Team FE give HHI deviation its within-team interpretation; opponent FE adjust for defence",
    recommended_role="Core control candidate", scientific_justification="Required by the RQ1 design (within-team association) and to absorb opponent strength.")
add(variable_name="assist_per_fga", research_purpose="Ball-movement style (sensitivity only)", pearson_with_outcome=r("assist_per_fga")[0], spearman_with_outcome=r("assist_per_fga")[1],
    relationship_shape="Clear positive, near linear", potential_multicollinearity=top_pairs("assist_per_fga"),
    mathematical_overlap=f"AST/FGA = (AST/FGM)*(FGM/FGA): it contains FG%, a direct outcome component (FG% vs ORtg r = {coup.loc['FG% vs est_ortg (outcome component; NOT a predictor)', 'pearson_r']:.2f}; AST/FGA vs FG% r = {coup.loc['assist_per_fga vs FG% (FGM/FGA)', 'pearson_r']:.2f}; AST/FGM vs ORtg only r = {coup.loc['AST/FGM (assisted share of makes) vs est_ortg', 'pearson_r']:.2f})",
    leakage_risk="High: mathematical coupling with shooting success", interpretation="The strong correlation mostly reflects made shots, not ball movement",
    recommended_role="Sensitivity analysis only", scientific_justification="Mechanical link with the outcome; would inflate fit without substantive meaning.")
add(variable_name="offensive_rebound_rate", research_purpose="Second-chance style (sensitivity only)", pearson_with_outcome=r("offensive_rebound_rate")[0], spearman_with_outcome=r("offensive_rebound_rate")[1],
    relationship_shape="Positive, near linear", potential_multicollinearity=top_pairs("offensive_rebound_rate"),
    mathematical_overlap="OREB is subtracted in the possession denominator: more OREB -> fewer estimated possessions -> higher ORtg for the same points",
    leakage_risk="High: mathematical coupling with the denominator", interpretation="Part of the association is mechanical",
    recommended_role="Sensitivity analysis only", scientific_justification="Report separately, never in the main model.")
add(variable_name="pts, fgm, ftm, fg3m, plus_minus, win_loss, est_possessions, fg/efg/ts %", research_purpose="Outcome components or outcome-determined variables",
    pearson_with_outcome=None, spearman_with_outcome=None, relationship_shape="Not assessed as predictors", potential_multicollinearity="n/a",
    mathematical_overlap="Numerator/denominator of est_ortg or functions of points", leakage_risk="Very high (target leakage)", interpretation="Would reproduce the outcome",
    recommended_role="Exclusion candidate", scientific_justification="Excluded since Part 2; listed for completeness.")
pd.DataFrame(rows).to_csv(T / "part5_feature_assessment.csv", index=False)

cands = [
    dict(id="C1", origin="PRE-SPECIFIED (RQ1, Part 2 / pre-analysis record)",
         research_question="Is within-team deviation in shot concentration associated with offensive efficiency after context controls?",
         null_hypothesis="beta_HHI_dev = 0 in est_ortg ~ hhi_deviation + team FE + opponent FE + home/away + rest + opponent rest (+/- 3PA rate)",
         alternative_hypothesis="beta_HHI_dev != 0 (two-sided)",
         variables="est_ortg; hhi_deviation (team means refit on the analysis sample); team_abbr; opponent_abbr; home_away; rest_days; opponent_rest_days; three_point_attempt_rate",
         proposed_test="OLS coefficient t-test with cluster-robust standard errors (clusters = teams; sensitivity: two-way team and game clustering); report 0.01*beta (or use 100*HHI_dev) and a CI",
         assumptions="Linear mean structure; correct cluster structure; enough clusters (30 teams); no influential tails driving the estimate",
         assumption_checks="Residual vs fitted and residual vs HHI_dev plots (incl. LOWESS); Cook's distance; refit without |HHI_dev| > 0.05; refit with / without overtime indicator",
         repeated_observations="Team fixed effects + cluster-robust SE by team; game-level dependence via two-way clustering as sensitivity",
         limitations="EDA already showed r about 0 on the same training data (exploratory knowledge); same-game endogeneity; association, not causation; a non-significant result is not proof of no effect (report CI / equivalence-style interpretation)"),
    dict(id="C2", origin="PRE-SPECIFIED context question (home/away is a planned control); paired design chosen after EDA",
         research_question="Do home teams post a higher estimated ORtg than their opponents in the same game?",
         null_hypothesis="Mean within-game difference (Home ORtg - Away ORtg) = 0",
         alternative_hypothesis="Mean difference != 0 (two-sided)",
         variables="est_ortg, home_away, game_id (games with an identified home team)",
         proposed_test="Paired t-test on game-level differences; Wilcoxon signed-rank test as non-parametric check",
         assumptions="Game-level differences independent; approximately symmetric distribution for Wilcoxon; normality of the mean difference (CLT, about 960 games)",
         assumption_checks="Histogram / QQ-plot of differences; influence of extreme blowouts; sign-test as robustness",
         repeated_observations="Pairing removes game-level shared factors (pace, referees); teams still recur across games -> sensitivity: cluster bootstrap over teams",
         limitations="Undetermined-venue games excluded; schedule (rest) differences may confound venue; descriptive mean so far +1.8 with SD 16.5"),
    dict(id="C3", origin="POST-EDA (generated after seeing the data; must be labelled exploratory)",
         research_question="Do teams with a more concentrated average shot distribution have higher average offensive efficiency (between-team association)?",
         null_hypothesis="Correlation between team-mean HHI and team-mean ORtg = 0 (n = 30 teams); equivalently between coefficient = 0 in a within-between (Mundlak) model",
         alternative_hypothesis="Correlation != 0 (two-sided)",
         variables="team means of hhi and est_ortg (training); or est_ortg ~ hhi_deviation + team_mean_hhi + controls without team FE",
         proposed_test="Pearson correlation test with Spearman as robustness (n = 30), or the Mundlak between coefficient with cluster-robust SE",
         assumptions="Team means independent; bivariate normality for Pearson (n = 30 is small)",
         assumption_checks="Scatter of team means; leave-one-team-out influence; Spearman agreement",
         repeated_observations="Aggregation to team level removes repeated rows; only 30 independent units",
         limitations="Post-EDA hypothesis (data-dredging risk); n = 30; ecological association with obvious confounders (team quality / star players); cannot be interpreted causally"),
    dict(id="C4", origin="POST-EDA (generated after seeing the data; must be labelled exploratory)",
         research_question="Is offensive efficiency more variable in games where the shot distribution is more dispersed than the team's norm?",
         null_hypothesis="ORtg variance equal across HHI-deviation quintiles",
         alternative_hypothesis="Variances differ (descriptive SD from about 15 in Q1 to about 10 in Q5)",
         variables="est_ortg, hhi_deviation quintile (display grouping)",
         proposed_test="Brown-Forsythe (median-based Levene) test; cluster-aware alternative: permutation test that shuffles within teams",
         assumptions="Independent groups (violated by paired rows / repeated teams); quintile cut-points fixed",
         assumption_checks="Group SD/IQR table; robustness to 3 or 10 groups; excluding overtime games",
         repeated_observations="Permutation within teams or cluster bootstrap to respect team dependence",
         limitations="Post-EDA; plausible mechanism (blowouts widen rotations and produce extreme efficiencies) is not tested; quintiles are not model variables"),
]
pd.DataFrame(cands).to_csv(T / "part5_confirmatory_candidates.csv", index=False)
print(pd.DataFrame(rows)[["variable_name", "pearson_with_outcome", "recommended_role"]].to_string(index=False))
print(pd.DataFrame(cands)[["id", "origin"]].to_string(index=False))
