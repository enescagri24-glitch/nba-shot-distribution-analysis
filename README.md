# NBA Shot Distribution & Offensive Efficiency

**Does it matter how a team spreads its shots? A within-team versus between-team analysis of the 2025-26 NBA regular season.**

![Same data, two different questions](figures/portfolio_between_vs_within.png)

## Kısa özet (Türkçe)

Bir takım şutlarını birkaç oyuncuda toplamalı mı, yoksa kadroya mı yaymalı? Bu çalışma, 2025-26 NBA normal sezonunun 2.460 takım-maç
gözlemiyle (modelleme örneği: 2.428) şut yoğunlaşmasını (Herfindahl-Hirschman endeksi, HHI) hücum verimliliğiyle (100 hücumdaki tahmini
sayı) ilişkilendiriyor. Ana bulgu bir **ayrım**: *Takımlar arasında*, şutlarını ortalamada daha çok yoğunlaştıran takımların verimliliği
daha yüksek (r = +0,58, n = 30, keşifsel). Ama *aynı takımın kendi maçları arasında*, kendi normundan daha yoğun oynadığı maçlarda belirgin
bir verimlilik farkı görünmüyor (+0,01 HHI sapması başına +0,10 sayı; %95 güven aralığı −0,19 ile +0,39). Şut dağılımı değişkenleri, ayrılmış
test setinde tahmin hatasını da anlamlı biçimde azaltmadı (ΔRMSE = +0,002; %95 bootstrap aralığı −0,079 ile +0,084). Bulgular gözlemseldir;
nedensellik ya da bir takıma "daha çok/az yoğunlaş" tavsiyesi olarak okunmamalıdır.

## The 60-second version

Teams spend their shots differently: some lean on one or two scorers, others spread attempts across the roster. I measured that with a
concentration index (HHI) and asked whether it relates to offensive efficiency (points per 100 possessions, estimated from box scores).
**The answer depends on what you compare.**

- **Across the league (30 team averages):** teams that concentrate their shots more tend to be more efficient. r = +0.58. This is an exploratory
  pattern that I noticed *after* looking at the data.
- **Within one team, game to game:** a game in which a team is more concentrated than its own norm is **not clearly** more efficient.
  +0.10 points per +0.01 of HHI deviation, 95 % CI [−0.19, +0.39].
- **For prediction:** adding the shot-distribution variables to a context-only model changed held-out error by 0.002 points of ORtg
  (95 % bootstrap interval [−0.079, +0.084]), which is practically nothing.

**Why it matters:** a pattern across teams can come from *who the teams are* (roster quality, star players; none of which I tested) rather than from
what any team does from one night to the next. So the cross-team result is not advice for a coach, and the within-team result does not rule out
small or non-linear effects. Nothing here shows causation.

## Results at a glance

| Question | Result |
|---|---|
| Within a team: concentration vs efficiency | No clear linear association: **+0.10** ORtg points per +0.01 HHI deviation, 95 % CI [−0.19, +0.39], p = 0.48 (training sample, 1,942 team-games) |
| Between teams: average concentration vs average efficiency | **r = +0.58** (Spearman +0.56), n = 30, exploratory and post hoc |
| Does it improve prediction? | Cross-validated ΔRMSE +0.024; **held-out test ΔRMSE +0.002**, 95 % bootstrap interval [−0.079, +0.084] |
| Best model | Elastic Net chosen by cross-validation before testing (test RMSE 10.211 vs 10.258 for the context-only model; Ridge was 10.192) |
| Side finding | Home teams' estimated ORtg is higher by **+1.82** points (dyadic 95 % CI [+1.30, +2.33], 966 games) |
| Honest caveat | R² is low (about 0.09 in cross-validation, 0.13-0.15 on the test set): most single-game variation is not explained by these variables |

Full tables and caveats: [`docs/findings.md`](docs/findings.md).

## What the data look like

<p align="center">
<img src="figures/fig4_hhi_deviation_and_ortg.png" width="720" alt="HHI deviation versus estimated ORtg, with team-specific correlations">
</p>

*Within-team view (training sample): no visible slope between how concentrated a team's shots are relative to its own norm and its efficiency
(a, b), flat across quintiles (c), and team-specific correlations scattered around zero (d).*

<p align="center">
<img src="figures/fig9_c1_adjusted_relationship.png" width="720" alt="Adjusted relationship: added-variable plot and confidence intervals">
</p>

*Adjusted within-team estimate (team and opponent fixed effects, venue, rest days): the interval comfortably includes zero.*

<p align="center">
<img src="figures/fig15_model_comparison.png" width="820" alt="Cross-validated model comparison">
</p>

*Seven models, grouped nested cross-validation: differences are small relative to fold-to-fold variation.*

## Skills this repository demonstrates

| Skill | Where to look |
|---|---|
| Collecting real sports data | `scripts/01-02`, [`data/README.md`](data/README.md) (2 API requests, unchanged raw files, SHA-256 hashes) |
| Data cleaning and data quality | `scripts/03-04`, [`results/data_quality_report.md`](results/data_quality_report.md) (30 PASS / 0 FAIL) |
| Exploratory data analysis | `scripts/10-11`, `17`; `figures/fig1`, `fig4`, `fig5`, `fig7` |
| Feature engineering (shot shares, HHI, HHI deviation, Top-k, ORtg) | `scripts/09`; [`docs/methodology.md`](docs/methodology.md) section 2 |
| Statistical inference | `scripts/19`: dyadic cluster-robust standard errors, paired tests; `tables/part6_*` |
| Regression analysis and fixed effects | Primary model C1 (team + opponent fixed effects); within vs between decomposition |
| Cross-validation | `scripts/21`: outer 5-fold grouped by game, inner 3-fold tuning |
| Regularisation | Ridge, Lasso and Elastic Net (M4-M6) |
| Model evaluation | `scripts/22-23`: locked held-out test with hashed predictions and a paired game-level bootstrap |
| Dimension reduction | `scripts/20`: correlation filter, PCA, t-SNE |
| Missing data | `scripts/15-16`: simulated gaps; median vs KNN vs iterative imputation |
| Scientific interpretation | [`docs/findings.md`](docs/findings.md): within vs between, what was *not* found, limitations |
| Reproducibility | seeds, pinned [`requirements.txt`](requirements.txt), numbered scripts, built-in checks (see below) |

## Method in brief

- **Unit:** one team's offence in one game (2,460 rows; 2,428 usable). The two rows of a game are not independent, so standard errors and
  cross-validation folds respect that.
- **Outcome:** estimated offensive rating = 100 × points / estimated possessions, with possessions = FGA + 0.44·FTA − OREB + TOV (not the official NBA rating).
- **Exposure:** Herfindahl-Hirschman index of the players' shot shares in a game, centred on the team's own average (HHI deviation).
- **Guardrails against fooling myself:** no shot-outcome variables as predictors; team averages and all preprocessing fitted inside training folds; the
  split is by game; the test set was opened once, after the final-model rule and settings were locked, and its predictions were frozen with a hash;
  uncertainty of the test comparison comes from a paired game-level bootstrap.

Details: [`docs/methodology.md`](docs/methodology.md).

## Limitations (read before quoting)

1. One season, one test set; the test set contains the same franchises as the training set.
2. The outcome is an unadjusted possession estimate; predictors and outcome come from the *same* game, so the models cannot forecast a game in advance.
3. Exploratory and confirmatory analyses used the same data; the between-team result was found after exploration and rests on 30 points.
4. The within-team result excludes large linear effects but not small, non-linear or absolute-size effects. Whether teams differ in the relationship
   was not formally tested.
5. Dyadic standard errors: the full covariance matrix is not positive semi-definite, so inference is limited to the one coefficient of interest.
6. Observational data: association, never causation.

## Repository map

```
README.md           this file
docs/               methodology, findings and limitations, data and attribution, AI use and contributions, references
scripts/            numbered pipeline (01 ... 24); run in the order below
tables/             aggregated result tables written by the scripts (index: tables/INDEX.md)
figures/            selected figures (PNG)
results/            data-quality report and box-score sample check
data/               README only; no NBA data are included
requirements.txt    pinned Python packages (Python 3.12 recommended)
```

## Reproduce

Python 3.12 is recommended. NBA data are **not** included; step 01 downloads them (2 requests) and step 04 is optional (3 more requests).

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
python scripts/01_acquire_nba_stats.py
python scripts/02_build_tables.py
python scripts/03_quality_checks.py
python scripts/09_build_analysis_dataset.py
python scripts/10_univariate_eda_tables.py
python scripts/11_univariate_figures.py
python scripts/06_data_dictionary.py          # needs the analysis dataset from step 09
python scripts/14_make_train_test_split.py
python scripts/15_missingness_inventory_mcar_eda.py
python scripts/16_imputation_comparison.py
python scripts/17_part5_bivariate_multivariate_eda.py
python scripts/18_part5_feature_assessment.py
python scripts/19_part6_confirmatory.py
python scripts/20_part7_feature_selection_pca_tsne.py
python scripts/21_part8a_modeling_cv.py        # about 40 s
python scripts/22_part8b_fit_predict_test.py --dry-run
python scripts/22_part8b_fit_predict_test.py   # opens the test set: run once
python scripts/23_part8b_test_metrics_bootstrap.py --self-test
python scripts/23_part8b_test_metrics_bootstrap.py
python scripts/24_portfolio_between_vs_within_figure.py
```

Honest status of reproduction: the shipped tables and figures are the originals written by these scripts in the original working
environment. **This repository snapshot has not been re-executed end to end**, because that needs a fresh NBA download. Script 24 stops
by itself if the recomputed numbers differ from the saved ones, and each stage writes its own consistency checks to `tables/*_checks.csv`.
A fresh download can differ slightly if the NBA corrects past box scores (compare the hashes in [`data/README.md`](data/README.md)).

## AI use and my role

I used AI assistants openly. The analysis scripts were written by Claude Code (Anthropic) **under my direction**. I set the research
questions, the outcome and exposure, the leakage rules and the validation protocol, approved each stage and the locked test protocol before the
test set was opened, verified the held-out numbers independently, and rewrote the paper myself. A second AI tool was used as an independent
check. Details, including what I did *not* do: [`docs/ai-use-and-contributions.md`](docs/ai-use-and-contributions.md).

## Origin and attribution

This study began in 2026 as a term project in a university statistical data-mining course (Middle East Technical University, Department
of Statistics). The course paper itself is not part of this repository; the repository presents the analysis, code and results on their own terms.

Data: NBA Stats (`stats.nba.com`) through the `nba_api` package, retrieved 2026-12-19; not redistributed here; independent of and not endorsed by the NBA
([details](docs/data-and-attribution.md)). Methods and sources: [`docs/references.md`](docs/references.md).

*Related project by the same author: [basketball-intelligence-lab-showcase](https://github.com/enescagri24-glitch/basketball-intelligence-lab-showcase), a basketball research platform and its research-method infrastructure.*

Author: Enes (GitHub: [@enescagri24-glitch](https://github.com/enescagri24-glitch))
