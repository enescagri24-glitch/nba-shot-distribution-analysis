# AI use and contributions

One person (the author) carried out this study together with AI assistants. The division of work is stated here so that the results can be
judged on their merits and the credit goes where it belongs.

## What I did

- Set the research direction and the two research questions (RQ1: association between shot concentration and efficiency; RQ2: incremental
  predictive value of shot-distribution variables) and the unit of analysis (team-game).
- Chose the outcome (estimated offensive rating) and the primary exposure (signed within-team HHI deviation), and the exclusion list that
  prevents target leakage: no shot-outcome variables and no possession estimate among the predictors.
- Required that team averages be computed from training data only and that the train/test split be made by game, so that the two rows of one
  game never fall on both sides of the split.
- Fixed the scope of the confirmatory analysis before it was run (one primary, one secondary and one exploratory contrast) and the
  feature-selection and PCA settings (|r| >= 0.90 filter, 90 % variance rule, t-SNE perplexities).
- Approved each stage's design before it was executed, approved the locked held-out-test protocol before the test set was opened, and reviewed
  the results of every stage.
- Verified the held-out test numbers independently before accepting them.
- Rewrote and finalised the written paper myself.

## What the AI assistants did

- **Claude Code (Anthropic)** wrote the analysis scripts (every script header says so), the table and figure generation, the data dictionary
  and the automated consistency checks. It also drafted design proposals (for example the missing-data experiment, the model set and tuning
  grids, and the bootstrap design) that I reviewed and approved or changed.
- A second AI tool, **Codex**, was used as an independent check of the primary inference (C1) and of the written interpretation. Its output was
  supplied by me. It reproduced the C1 estimate and standard error, and it exposed one wrong sentence (how the test RMSE compares with the
  cross-validation range), which was corrected.
- **ChatGPT** and Claude assisted with report structure, translation, statistical interpretation and formatting, as disclosed in the paper.

## How to read the repository with that in mind

- The code is AI-written under my direction. I did not hand-write the scripts.
- Numbers in tables and figures come from the scripts. Numbers quoted in the README and in `docs/` were cross-checked against those tables.
- One item was added for this presentation and is labelled as such: `scripts/24_portfolio_between_vs_within_figure.py` re-draws two
  already-reported descriptive results as a single figure and refuses to draw unless the recomputed statistics equal the saved ones.
- The project kept an internal research log (not published) with decision records written before each stage's results were produced.
  It is **not** a formal pre-registration: the exploratory results had already been seen when the confirmatory analyses were specified,
  and the paper says so.
