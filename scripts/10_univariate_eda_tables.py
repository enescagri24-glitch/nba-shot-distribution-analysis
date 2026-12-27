"""Step 10 (Part 3) - Univariate descriptive tables and IQR outlier flags.

AI-assisted code (Claude Code, Anthropic), written under the author's direction - see the repository README (AI use and contributions).

Input : data/processed/analysis_dataset.csv
Output: tables/univariate_numeric_summary.csv   (full sample n=2460 and model-eligible n=2428)
        tables/univariate_categorical_frequencies.csv
        tables/outlier_summary.csv               (Tukey fences, both samples)
        tables/outlier_flagged_rows.csv          (row-level flags, model-eligible sample)

Single-variable summaries only: no correlation, no relationship with the dependent variable.
Nothing is deleted, winsorized or transformed. Skewness = sample (bias-adjusted) skewness and
excess kurtosis = bias-adjusted Fisher excess kurtosis (pandas .skew()/.kurt(); 0 for a normal law).
Outlier rule: Tukey fences Q1 - 1.5*IQR and Q3 + 1.5*IQR (outlier, counted in n_outliers_total); beyond 3*IQR = extreme
(n_extreme is a SUBSET of n_outliers_total, never an additional count; n_mild_only = total - extreme).
"""
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
data = pd.read_csv(ROOT / "data" / "processed" / "analysis_dataset.csv", dtype={"game_id": str})

NUMERIC = ["est_ortg", "est_possessions", "hhi", "mean_team_hhi", "hhi_deviation", "top1_fga_share",
           "top2_fga_share", "n_shooters", "active_players", "three_point_attempt_rate", "assist_per_fga",
           "offensive_rebound_rate", "rest_days", "opponent_rest_days"]
CATEGORICAL = ["home_away", "is_overtime", "ot_periods", "model_eligible", "rest_days", "opponent_rest_days", "team_abbr", "opponent_abbr"]
samples = {"full_2460": data, "model_eligible_2428": data[data.model_eligible == 1]}

summary_rows, outlier_rows, flagged = [], [], []
for sample_name, frame in samples.items():
    for column in NUMERIC:
        x = frame[column]
        valid = x.dropna()
        q1, q3 = valid.quantile(0.25), valid.quantile(0.75)
        iqr = q3 - q1
        summary_rows.append({
            "sample": sample_name, "variable": column, "n_valid": int(valid.size), "n_missing": int(x.isna().sum()),
            "mean": valid.mean(), "median": valid.median(), "std": valid.std(ddof=1), "variance": valid.var(ddof=1),
            "min": valid.min(), "max": valid.max(), "q1": q1, "q3": q3, "iqr": iqr,
            "p5": valid.quantile(0.05), "p95": valid.quantile(0.95), "skewness": valid.skew(), "excess_kurtosis": valid.kurt()})
        lo_mild, hi_mild = q1 - 1.5 * iqr, q3 + 1.5 * iqr
        lo_ext, hi_ext = q1 - 3 * iqr, q3 + 3 * iqr
        low_mild, high_mild = valid < lo_mild, valid > hi_mild
        rule_applicable = bool(iqr > 0)  # with IQR = 0 (e.g. rest_days: Q1 = Q3 = 1) the Tukey rule is degenerate
        na = lambda value: value if rule_applicable else pd.NA
        outlier_rows.append({
            "sample": sample_name, "variable": column, "n_valid": int(valid.size), "lower_fence": lo_mild, "upper_fence": hi_mild,
            "n_below_lower": na(int(low_mild.sum())), "n_above_upper": na(int(high_mild.sum())),
            "n_outliers_total": na(int((low_mild | high_mild).sum())), "pct_outliers_total": na(100 * (low_mild | high_mild).mean()),
            "n_extreme": na(int(((valid < lo_ext) | (valid > hi_ext)).sum())),  # SUBSET of n_outliers_total (beyond 3*IQR)
            "n_mild_only": na(int((low_mild | high_mild).sum()) - int(((valid < lo_ext) | (valid > hi_ext)).sum())),
            "iqr_rule_applicable": rule_applicable})
        if sample_name == "model_eligible_2428" and rule_applicable:
            mask = (x < lo_mild) | (x > hi_mild)
            for idx in frame.index[mask.fillna(False)]:
                flagged.append({"game_id": data.at[idx, "game_id"], "game_date": data.at[idx, "game_date"], "team_abbr": data.at[idx, "team_abbr"],
                                "variable": column, "value": x.at[idx], "side": "low" if x.at[idx] < lo_mild else "high",
                                "extreme_3iqr": bool(x.at[idx] < lo_ext or x.at[idx] > hi_ext)})

pd.DataFrame(summary_rows).to_csv(ROOT / "tables" / "univariate_numeric_summary.csv", index=False)
pd.DataFrame(outlier_rows).to_csv(ROOT / "tables" / "outlier_summary.csv", index=False)
pd.DataFrame(flagged).to_csv(ROOT / "tables" / "outlier_flagged_rows.csv", index=False)

freq_rows = []
for sample_name, frame in samples.items():
    for column in CATEGORICAL:
        counts = frame[column].value_counts(dropna=False).sort_index()
        for level, count in counts.items():
            freq_rows.append({"sample": sample_name, "variable": column, "level": level, "frequency": int(count),
                              "percent": 100 * count / len(frame), "n_distinct_levels": int(frame[column].nunique())})
pd.DataFrame(freq_rows).to_csv(ROOT / "tables" / "univariate_categorical_frequencies.csv", index=False)
print("tables written:", len(summary_rows), "numeric rows,", len(outlier_rows), "outlier rows,", len(flagged), "flagged rows,", len(freq_rows), "frequency rows")

# Between-team share of variance (univariate descriptive; NOT a relationship with the dependent variable):
# share = variance of the team means / total variance, over the model-eligible sample.
eligible = samples["model_eligible_2428"]
share_rows = []
for column in ["est_ortg", "hhi", "top1_fga_share", "n_shooters", "active_players", "three_point_attempt_rate"]:
    team_means = eligible.groupby("team_abbr")[column].transform("mean")
    share_rows.append({"variable": column, "between_team_variance_share": team_means.var(ddof=1) / eligible[column].var(ddof=1),
                       "sd_total": eligible[column].std(ddof=1), "sd_of_team_means_over_rows": team_means.std(ddof=1)})
pd.DataFrame(share_rows).to_csv(ROOT / "tables" / "between_team_variance_share.csv", index=False)
print(pd.DataFrame(share_rows).round(4).to_string())
