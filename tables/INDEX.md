# Table index

Aggregated results written by the analysis scripts (no row-level or player-level data). The `partN_` prefix is the stage in which the
study was built (5 = bivariate/multivariate EDA, 6 = inference, 7 = feature selection and PCA, 8a = cross-validated modelling,
8b = held-out test). Row-level outputs (flagged outliers, most influential observations) are produced by the scripts but not shipped.

| Group | Tables | What they contain |
|---|---|---|
| Data quality and dictionary | `quality_checks`, `missing_values_summary`, `data_dictionary`, `feature_validation`, `split_checks` | 30 PASS / 0 FAIL / 14 INFO source checks; 69-variable dictionary; analysis-table validation; train/test split checks |
| Descriptive | `univariate_numeric_summary`, `univariate_categorical_frequencies`, `between_team_variance_share` | Summary statistics; share of variance between vs within teams |
| Bivariate / multivariate EDA (training) | `part5_primary_relationship`, `part5_hhi_dev_quintiles`, `part5_team_specific_correlations`, `part5_outcome_correlations`, `part5_corr_pearson`, `part5_confirmatory_candidates` | HHI deviation vs ORtg; quintile summary; one within-team correlation per team; correlations with the outcome; candidate list for the confirmatory step |
| Missing-data experiment | `imputation_performance_summary`, `imputation_settings`, `imputation_distribution_comparison` | Median vs KNN vs iterative imputation on simulated gaps |
| Inference (C1, C2, C3) | `part6_c1_coefficients`, `part6_c1_effect_sizes`, `part6_c1_vif`, `part6_c1_diagnostics`, `part6_c1_leave_one_franchise_out`, `part6_c2_home_away`, `part6_c2_assumptions`, `part6_c3_summary`, `part6_checks` | Primary fixed-effects estimate with three kinds of standard error; effect sizes; diagnostics; leave-one-team-out; home vs away; team-average correlation |
| Feature selection and PCA | `part7_feature_selection`, `part7_pca_variance`, `part7_pca_coefficients_loadings`, `part7_pca_retention`, `part7_pc_outcome_correlations`, `part7_tsne_comparison`, `part7_vif`, `part7_checks` | Correlation filter, PCA variance and loadings, t-SNE quality, variance inflation |
| Cross-validated modelling | `part8a_performance`, `part8a_comparisons`, `part8a_fold_metrics`, `part8a_regularized_full_training`, `part8a_ols_coefficients`, `part8a_ols_diagnostics`, `part8a_imputation_sensitivity`, `part8a_checks` | Out-of-fold metrics for M0-M6, paired comparisons, final penalties, OLS coefficients and diagnostics |
| Held-out test | `part8b_model_settings`, `part8b_training_reference`, `part8b_test_performance`, `part8b_test_comparisons`, `part8b_cv_vs_test`, `part8b_bootstrap_summary`, `part8b_metric_checks`, `part8b_fit_checks` | Locked settings, SHA-256 of the frozen test predictions, test metrics, comparisons, bootstrap summary |

The data dictionary (`data_dictionary.csv`) keeps its original wording, including the note that the possession estimate began as a
"course-project proxy": the study started in a university course (see the README).
