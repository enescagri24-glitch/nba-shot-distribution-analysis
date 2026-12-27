# Findings and limitations

All figures and tables referenced here are in `figures/` and `tables/` (index: [`tables/INDEX.md`](../tables/INDEX.md)).
Everything is **observational**; nothing here establishes causation.

## At a glance

| Question | Result |
|---|---|
| **RQ1.1** Within a team, is a game with more concentrated shots (than that team's norm) linked to higher efficiency? | **No clear linear association.** +0.10 ORtg points per +0.01 HHI deviation, 95 % CI [−0.19, +0.39], p = 0.48. Per one standard deviation of HHI deviation: +0.20, CI [−0.37, +0.77] |
| **RQ1.2** Across teams, do teams that concentrate shots more have higher average efficiency? | **Yes, as an exploratory pattern.** r = +0.58 (Spearman +0.56), n = 30 team averages. Seen after looking at the data; no test |
| **RQ2.1** Do shot-distribution variables improve out-of-sample prediction of ORtg beyond context variables? | **Hardly.** Cross-validated ΔRMSE = +0.024; held-out test ΔRMSE = +0.002, 95 % bootstrap interval [−0.079, +0.084] |
| **RQ2.2** Do feature selection, dimension reduction or regularisation change that? | **Slightly, and not demonstrably.** M2 and M3 behave like M1; the penalised models are a little better but the differences were not tested |
| Side result (C2) | The home team's estimated ORtg is higher by +1.82 points (dyadic 95 % CI [+1.30, +2.33], 966 games) |

## 1. Within teams versus between teams

![Between vs within](../figures/portfolio_between_vs_within.png)

The same two variables give two different answers depending on what is compared:

- **Across the league**, teams whose shots are on average more concentrated tend to have higher average ORtg (panel a).
- **Inside one team**, games in which that team's shots are more concentrated than usual are not clearly more efficient (panel b).
  The raw correlation is −0.0005; after adjusting for team, opponent, venue and rest, the slope is small and statistically indistinguishable from zero.

Only 7 % of the variance of ORtg lies between teams, but 20 % of the variance of HHI does, which is why the pooled team-game correlation
(r = +0.070) is weak and appears to come largely from team differences.

**What can and cannot be said.**
Team quality, the presence of star players and roster composition are candidate explanations for the between-team pattern; **none was
tested here.** The between-team figure rests on 30 points, was found after exploratory analysis, and cannot be used to advise an individual
team to concentrate or spread its shots. The within-team result excludes large *linear* effects (per standard deviation, between −0.37
and +0.77 ORtg points) but cannot rule out small effects, non-linear effects, or an association with the *absolute* deviation (the sign was
modelled, not the size).

Individual teams differ: team-specific within-team correlations range from −0.56 to +0.34 (13 negative, 17 positive; 58-71 games each).
With a standard error of about 0.12 per team, these differences are not distinguishable from noise, and heterogeneity was not formally
tested (`figures/fig4_hhi_deviation_and_ortg.png`, panel d).

## 2. Inference results (training sample, 1,942 team-games)

| Analysis | Estimate | 95 % CI | p |
|---|---|---|---|
| C1: ORtg per +0.01 HHI deviation (team + opponent fixed effects, dyadic SE 0.141) | +0.101 | [−0.189, +0.390] | 0.48 |
| C1 with 3-point attempt rate added | +0.116 | [−0.168, +0.399] | 0.41 |
| C1 with game-clustered SE (0.133), sensitivity | +0.101 | [−0.160, +0.361] | 0.45 |
| C2: home minus away ORtg, paired t | +1.82 | [+0.77, +2.86] | 0.0006 |
| C2: same difference, dyadic SE 0.254 | +1.82 | [+1.30, +2.33] | < 0.001 |
| C3: correlation of 30 team averages | r = +0.58 | no test | exploratory |

The p-values come from different standard errors and are not interchangeable. The incremental R² of HHI deviation in C1 is 0.0003.
The estimate is stable when franchises are removed one at a time (+0.04 to +0.20) and the variance inflation of the exposure is 1.05.

**Caveat on the standard errors.** The full dyadic covariance matrix is not positive semi-definite (a consequence of the fixed-effect dummies),
so inference was restricted to the single coefficient of interest; the variance of that coefficient is positive and stable. An
independent external check (a second AI tool, supplied by the author and not reproduced by a script in this repository) reached the same
estimate and standard error, and +0.098 (SE 0.138) after excluding the five "Undetermined" games.

## 3. Prediction results (cross-validation on 1,942 rows; held-out test on 486 rows)

| Model | CV RMSE | Test RMSE | CV MAE | Test MAE | CV R² | Test R² |
|---|---|---|---|---|---|---|
| M0 context only | 11.318 | 10.258 | 9.015 | 8.333 | 0.085 | 0.134 |
| M1 + 4 shot variables | 11.294 | 10.256 | 9.003 | 8.336 | 0.089 | 0.134 |
| M2 filtered OLS | 11.307 | 10.236 | 9.017 | 8.296 | 0.087 | 0.138 |
| M3 PCR (k = 2) | 11.313 | 10.215 | 9.017 | 8.290 | 0.086 | 0.141 |
| M4 Ridge | 11.243 | **10.192** | 8.946 | 8.290 | 0.098 | 0.145 |
| M5 Lasso | 11.271 | 10.244 | 8.992 | 8.325 | 0.093 | 0.136 |
| M6 Elastic Net (final model) | **11.238** | 10.211 | 8.949 | 8.316 | 0.098 | 0.142 |

RMSE and MAE are in ORtg points; bold marks the lowest cross-validated and the lowest test RMSE. The final model (M6) was chosen by cross-validation
before the test set was opened; on the test set Ridge (M4) was marginally lower (10.192 vs 10.211, no uncertainty estimate for that 0.020 difference).
All values are rounded from the saved tables (`part8a_performance`, `part8b_test_performance`). One cell differs by 0.001 from the written paper:
M6's test MAE is 8.31646 in the saved output, which rounds to 8.316; the paper prints 8.317 (a double rounding via 8.3165).

- **Adding the shot variables to the context model:** test RMSE 10.258 → 10.256 (ΔRMSE +0.002, 0.02 %). The upper end of the bootstrap
  interval (+0.084) is below the 0.10 reference fixed in advance, so an improvement of that size is not supported; the interval includes zero.
- **Penalised models versus M1:** test RMSE lower by 0.064 (Ridge), 0.044 (Elastic Net) and 0.012 (Lasso); without uncertainty estimates these
  are not evidence of a better model.
- **Both R² values are low** (about 0.09 in cross-validation, 0.13 to 0.15 on the test set): most variation in single-game efficiency is
  not explained by these variables.

![Model comparison](../figures/fig15_model_comparison.png)
![Bootstrap ΔRMSE](../figures/fig20_bootstrap_delta_rmse.png)

## 4. Weak, odd or uninterpreted results (kept on purpose)

- **Test error is lower than cross-validation error for every model** (10.19-10.26 vs a fold range of 10.50-11.76). The test ORtg has a smaller
  standard deviation (11.03 vs 11.84 in training), which may explain part of it; this cannot be settled with the data at hand, and a lower
  test RMSE is not by itself evidence of better generalisation.
- **The HHI-deviation coefficient inside M1 (+1.40 per 0.01) is not interpreted.** It is a conditional effect given Top-1 share, Top-2 share and
  the number of shooters, these variables are strongly collinear (VIF 12-14), and the HHI and Top-2 coefficients partly offset each other.
  The combined concentration axis (first principal component) has a small coefficient (+0.37, 95 % CI [−0.05, +0.79]).
- **t-SNE clusters mostly reflect the discrete number of shooters** (96.7 % of a point's ten nearest neighbours share it, against 22.2 % by
  chance), not distinct playing styles. PCA components correlate weakly with ORtg (0.035 and 0.110).
- **Heteroskedasticity:** in C1 the residual SD is about 13.1 in the lowest fifth of HHI deviation and about 10 elsewhere (the dyadic
  standard errors are robust to this). The M1 residuals are also heteroskedastic (Breusch-Pagan p of about 3e-8), which is why M1
  coefficients are reported with game-clustered errors. A slight inverted-U in M1 residuals across the number of active players was
  detected and left unmodelled to protect the locked test.

## 5. Limitations

1. The outcome is an unadjusted possession estimate from a team's own box score, not official possessions.
2. Predictors and outcome come from the same game, and FGA enters both the shot shares and the possession estimate; the models describe
   efficiency given same-game information and **cannot forecast a game in advance**.
3. Exploratory and confirmatory analyses used the same data, and the between-team result was found after exploration.
4. One season and one test set; the test set contains the same franchises as the training set.
5. Imputation was assessed only under missing-completely-at-random masking.
6. Curvature in the number of active players was detected but not modelled.

Future work could use several seasons and pre-game information, test heterogeneity across teams formally, and study the absolute size of the deviation.
