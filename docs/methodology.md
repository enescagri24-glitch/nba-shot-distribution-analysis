# Methodology

## 1. Unit of analysis and sample

- One row is **one team's offence in one game** (a *team-game*). Each game contributes two rows that share the same game, so rows are
  **not independent**. This drives the choice of standard errors and of cross-validation folds.
- NBA 2025-26 regular season: 30 teams, 1,230 games, 2,460 team-game rows (and 26,651 player-game rows, used to build shot shares).
- **Modelling sample: 2,428 team-games.** 16 games (32 rows) are dropped because the first game of a team's season has no defined
  rest-day count. Five games with no identifiable home team stay in the sample as a separate venue category ("Undetermined").
- **Permanent split by `game_id`** (seed 411): training 971 games / 1,942 rows, test 243 games / 486 rows. Both rows of a game
  always sit on the same side.

## 2. Measures

| Quantity | Definition | Note |
|---|---|---|
| Estimated possessions | `Poss = FGA + 0.44·FTA − OREB + TOV` | Box-score formula from Kubatko et al. [1]; correlates about 0.95 with true possessions but overestimates by about 1.5 per game |
| Estimated offensive rating (outcome) | `ORtg = 100 · PTS / Poss` | **Not** the official NBA Offensive Rating |
| Shot share | `s_i = FGA_i / team FGA` for each player i in that game | Players with no shot attempt have share 0 |
| HHI | `HHI = Σ s_i²`, with `1/k ≤ HHI ≤ 1` (k = number of shooters) | Five equal shooters give 0.20; shares (0.40, 0.20, 0.20, 0.10, 0.10) give 0.26 |
| HHI deviation (primary exposure) | `HHI_dev = HHI(game) − team's average HHI` | Signed: positive means more concentrated than that team's own norm |
| Other shot-distribution variables | Top-1 and Top-2 FGA share, number of shooters | |
| Context variables | team, opponent, venue, own and opponent rest days, 3-point attempt rate, active players | |

HHI is a market-concentration index [3]. Applying it to shot shares within a team-game is this project's own operationalisation
(see the note on novelty in [`references.md`](references.md)). Team averages used for centring are computed **from training data only**,
and again inside each training fold during cross-validation. The full-season centring used in some descriptive tables is never used in a model.

## 3. Leakage control

- **Excluded as predictors:** points, field goals made, shooting percentages and the possession estimate (the outcome is computed from them);
  assists per attempt and offensive-rebound rate (an assist needs a made shot; offensive rebounds enter the possession estimate).
- **Fitted inside each training fold only:** team means, standardisation, the correlation filter, PCA, categorical encoding and (for one
  sensitivity model) imputation.
- **Test set:** untouched for method choice, imputation comparison and hyperparameter tuning; used once, after the protocol was locked.
- **Limitation that remains:** predictors and outcome come from the same game (FGA enters both the shot shares and the possession estimate).

## 4. Statistical inference (training sample)

| Contrast | Role | Method |
|---|---|---|
| **C1** (RQ1.1) | primary, within teams | OLS of `ORtg` on `100·HHI_dev` with team fixed effects, opponent fixed effects, venue and both teams' rest days. Dyadic cluster-robust standard errors (observations that share a team are allowed to be correlated) [9], t(29) reference. Sensitivity: add 3-point attempt rate; game-clustered standard errors alongside |
| **C2** | secondary | Home minus away ORtg within the same game (966 complete pairs): paired t-test and the dyadic standard error |
| **C3** (RQ1.2) | exploratory, between teams | Correlation of the 30 team averages (HHI vs ORtg). Found after looking at the data; no test |

Team fixed effects absorb everything that is constant for a team across the season (for example roster quality), so C1 estimates a
**within-team** association [4]. Diagnostics: variance inflation, residual and Q-Q checks, influence measures, leave-one-franchise-out.

## 5. Missing-data experiment

The modelling data are complete, so missingness was **simulated**: 5 % of the cells of eight predictors in the training sample were
masked completely at random (777 of 15,536 cells, seed 411). Median, k-nearest-neighbour (k = 5) and iterative (BayesianRidge, chained
equations [7], [8]) imputation were compared with grouped 5-fold cross-validation, each imputer fitted inside the training part of a fold,
using standardised RMSE and distribution preservation. Imputation enters only this experiment and the sensitivity model M1-IMP; the main
models use the complete data. Only the missing-completely-at-random case [6] was assessed.

## 6. Feature selection and dimension reduction (training sample)

- **Correlation filter:** a variable is dropped if |r| ≥ 0.90 with an earlier kept variable (order: HHI deviation, Top-1, Top-2, number of shooters).
  Top-2 is dropped (r = 0.912 with Top-1).
- **PCA** on the four standardised shot variables, 90 % cumulative-variance rule: k = 2 (74.4 % and 19.4 %, total 93.8 %).
- **t-SNE** (perplexities 10, 30, 50) for visualisation only; it cannot map new observations and is not a model input [11].

## 7. Models and validation

| Model | Predictors |
|---|---|
| M0 | context only (OLS, 64 predictors) |
| M1 | M0 + the four shot-distribution variables (OLS) |
| M2 | M0 + the shot variables kept by the correlation filter (OLS) |
| M3 | M0 + the first two principal components of the shot variables (principal-component regression) |
| M4 / M5 / M6 | M1's predictors with Ridge / Lasso / Elastic Net penalties [10], [12] |

- **Cross-validation:** outer 5-fold `GroupKFold` by game (seed 411) produces out-of-fold predictions for all 1,942 training rows; an inner
  3-fold loop selects the penalty (and the L1 ratio). Final hyperparameters come from 5-fold CV on the whole training sample with the same
  grids (Ridge alpha 316; Lasso alpha 0.1; Elastic Net alpha 0.316, L1 ratio 0.1).
- **Primary comparison for RQ2.1:** `ΔRMSE = RMSE(M0) − RMSE(M1)`; positive means the shot variables reduce the error.
- **Final-model rule fixed before testing:** lowest out-of-fold RMSE (this selected M6, Elastic Net).
- **Held-out test:** each model fitted once on the 1,942 training rows; the 486 test predictions were frozen and their SHA-256 hash recorded
  (`tables/part8b_training_reference.csv`). Uncertainty of the test ΔRMSE: paired bootstrap that resamples the 243 test **games** 10,000 times.
  A difference of 0.10 RMSE points was recorded in advance as a pragmatic reference; **no formal equivalence test was run.**

## 8. Built-in checks

Each analysis script writes consistency checks to `tables/*_checks.csv` (for example fold structure, no shared games between folds,
test-set separation, metric re-computation, bootstrap self-test). Script 22 has a `--dry-run` mode and script 23 a `--self-test` mode.
