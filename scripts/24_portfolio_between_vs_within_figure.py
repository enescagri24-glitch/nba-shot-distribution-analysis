"""Step 24 (portfolio figure) - the between-team vs within-team contrast in one picture.

Input : data/processed/analysis_dataset.csv, data/processed/split_assignment.csv,
        tables/part6_c3_summary.csv, tables/part5_primary_relationship.csv, tables/part6_c1_coefficients.csv
Output: figures/portfolio_between_vs_within.png

Added for the portfolio presentation of this study. It estimates NOTHING new: it re-draws two descriptive
results that are already reported (the team-average association, n = 30 teams, and the within-team
association on the training sample, n = 1,942 team-games) and it STOPS if the statistics recomputed here
differ from the values saved by the analysis scripts (19 and 17).

AI-assisted code (Claude Code, Anthropic), written under the author's direction - see the repository README
(AI use and contributions).

Usage:  python scripts/24_portfolio_between_vs_within_figure.py [--root PATH] [--out-dir PATH]
        --root     project folder that holds data/ and tables/ (default: the folder above scripts/)
        --out-dir  where the PNG is written (default: <root>/figures)
"""
import argparse
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker
import numpy as np
import pandas as pd
from statsmodels.nonparametric.smoothers_lowess import lowess

NAVY, TEAL, OCHRE, GREY = "#1f3b5a", "#0f7c86", "#c9861a", "#6b7280"

parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
parser.add_argument("--root", type=Path, default=Path(__file__).resolve().parents[1])
parser.add_argument("--out-dir", type=Path, default=None)
args = parser.parse_args()
ROOT = args.root.resolve()
OUT = (args.out_dir or ROOT / "figures").resolve()

needed = [ROOT / "data/processed/analysis_dataset.csv", ROOT / "data/processed/split_assignment.csv",
          ROOT / "tables/part6_c3_summary.csv", ROOT / "tables/part5_primary_relationship.csv",
          ROOT / "tables/part6_c1_coefficients.csv"]
absent = [str(p) for p in needed if not p.exists()]
if absent:
    sys.exit("Missing inputs (run the pipeline first, see README):\n  " + "\n  ".join(absent))

# ---- training sample, exactly as in scripts/19_part6_confirmatory.py -------------------------------------
split = pd.read_csv(ROOT / "data/processed/split_assignment.csv", dtype={"game_id": str})
train_keys = split.loc[split.split == "train", ["game_id", "team_id"]]
analysis = pd.read_csv(ROOT / "data/processed/analysis_dataset.csv", dtype={"game_id": str})
tr = analysis.merge(train_keys, on=["game_id", "team_id"], how="inner").copy()
tr["mean_team_hhi_train"] = tr.groupby("team_id").hhi.transform("mean")
tr["hhi_deviation_train"] = tr.hhi - tr.mean_team_hhi_train

# ---- between-team view: one point per team (training-sample averages) ------------------------------------
tm = tr.groupby("team_id").agg(hhi=("hhi", "mean"), ortg=("est_ortg", "mean"), abbr=("team_abbr", "first"))
r_between = tm.hhi.corr(tm.ortg)
rho_between = tm.hhi.corr(tm.ortg, method="spearman")

# ---- within-team view: team-game HHI deviation vs estimated ORtg (as in the Part 5 primary relationship) ----
r_within = tr.hhi_deviation_train.corr(tr.est_ortg)
rho_within = tr.hhi_deviation_train.corr(tr.est_ortg, method="spearman")

# ---- consistency gate: recomputed values must equal the values saved by the analysis scripts --------------
c3 = pd.read_csv(ROOT / "tables/part6_c3_summary.csv").set_index("quantity").value
p5 = pd.read_csv(ROOT / "tables/part5_primary_relationship.csv").set_index("quantity").value
c1 = pd.read_csv(ROOT / "tables/part6_c1_coefficients.csv")
c1 = c1[(c1.model == "C1 primary") & c1.inference.str.startswith("dyadic")].iloc[0]
checks = {
    "n team means": (len(tm), float(c3["n team means"])),
    "between Pearson r": (r_between, float(c3["Pearson r team-mean HHI vs team-mean ORtg (Part 5, post-EDA)"])),
    "between Spearman rho": (rho_between, float(c3["Spearman rho (Part 5)"])),
    "within n": (len(tr), float(p5["n (training team-games)"])),
    "within Pearson r": (r_within, float(p5["pearson_r"])),
    "within Spearman rho": (rho_within, float(p5["spearman_rho"])),
}
bad = {k: v for k, v in checks.items() if abs(v[0] - v[1]) > 1e-9}
if bad:
    sys.exit(f"Recomputed statistics differ from the saved results - figure not drawn: {bad}")
print("consistency gate passed:", {k: round(v[0], 4) for k, v in checks.items()})

# ---- draw -----------------------------------------------------------------------------------------------
plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False})
fig, (a, b) = plt.subplots(1, 2, figsize=(12.2, 5.2), gridspec_kw={"wspace": 0.28})

fmt = lambda v, p: f"{v:+.{p}f}".replace("-", "−")  # typographic minus sign

# label offsets (points); the default is up-right, a few nearby teams are nudged apart so that no label overlaps
NUDGE = {"LAC": (-20, 4), "HOU": (5, 3), "ATL": (-18, 4), "TOR": (5, -9), "DAL": (-19, -10), "SAC": (5, 3),
         "MIL": (5, 4), "POR": (5, -9), "MEM": (-22, -2)}
a.scatter(tm.hhi, tm.ortg, s=34, color=NAVY, zorder=3)
for row in tm.itertuples():
    a.annotate(row.abbr, (row.hhi, row.ortg), xytext=NUDGE.get(row.abbr, (3.5, 3)), textcoords="offset points",
               fontsize=7, color=GREY)
slope, intercept = np.polyfit(tm.hhi, tm.ortg, 1)
xs = np.linspace(tm.hhi.min(), tm.hhi.max(), 50)
a.plot(xs, intercept + slope * xs, ls="--", color=OCHRE, lw=1.6, zorder=2)
a.set_title("(a) Between teams: 30 team averages", loc="left", fontweight="bold")
a.set_xlabel("Team's average HHI over the season (higher = shots more concentrated)")
a.set_ylabel("Team's average estimated ORtg")
a.text(0.04, 0.96, f"Pearson r = {fmt(r_between, 2)}   Spearman = {fmt(rho_between, 2)}\nn = 30 teams   exploratory (seen after EDA)",
       transform=a.transAxes, va="top", fontsize=9,
       bbox=dict(boxstyle="round", fc="white", ec="#d1d5db"))
a.grid(alpha=0.25)

b.scatter(tr.hhi_deviation_train, tr.est_ortg, s=7, alpha=0.18, color=NAVY, linewidths=0)
sm = lowess(tr.est_ortg, tr.hhi_deviation_train, frac=0.3, it=3)
b.plot(sm[:, 0], sm[:, 1], color=TEAL, lw=2.2)
b.axvline(0, color=GREY, ls=":", lw=1)
b.set_title("(b) Within teams: 1,942 team-games", loc="left", fontweight="bold")
b.set_xlabel("HHI deviation: this game's HHI minus the team's own average")
b.set_ylabel("Estimated ORtg in that game")
b.text(0.04, 0.96, f"Pearson r = {fmt(r_within, 3)}   Spearman = {fmt(rho_within, 3)}\n"
                   f"Adjusted slope (team + opponent fixed effects): {fmt(c1.estimate, 2)} ORtg points\n"
                   f"per +0.01 HHI deviation, 95% CI [{fmt(c1.ci_low, 2)}, {fmt(c1.ci_high, 2)}]",
       transform=b.transAxes, va="top", fontsize=9, bbox=dict(boxstyle="round", fc="white", ec="#d1d5db"))
b.xaxis.set_major_locator(matplotlib.ticker.MultipleLocator(0.05))
b.grid(alpha=0.25)

fig.suptitle("Same data, two different questions: shot concentration and offensive efficiency", fontsize=13,
             fontweight="bold", x=0.02, ha="left", y=0.99)
fig.text(0.02, -0.035, "NBA 2025-26 regular season, training sample (1,942 team-games from 971 games, 30 teams). Note the different y-axis scales "
         "(team averages in (a), single games in (b)).\nObservational and descriptive: a pattern across teams is not advice for any single team, "
         "and neither panel shows causation.", fontsize=8, color=GREY, ha="left", va="top")
OUT.mkdir(parents=True, exist_ok=True)
fig.savefig(OUT / "portfolio_between_vs_within.png", dpi=200, bbox_inches="tight")
print("written:", OUT / "portfolio_between_vs_within.png")
