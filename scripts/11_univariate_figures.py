"""Step 11 (Part 3) - Univariate EDA figures (single-variable distributions only).

AI-assisted code (Claude Code, Anthropic), written under the author's direction - see the repository README (AI use and contributions).

Input : data/processed/analysis_dataset.csv  (model-eligible sample, n = 2428)
Output: figures/fig1_outcome_and_concentration.(png|pdf)
        figures/fig2_shot_distribution_measures.(png|pdf)
        figures/fig3_context_and_style.(png|pdf)
        figures/figS1_boxplots_continuous.(png|pdf)     (supplementary)

No figure shows a relationship between the dependent variable and an explanatory variable
(panel (d) of Fig. 1 shows the distribution of ONE variable, HHI, by team).
PNG at 300 DPI plus vector PDF. Gaussian KDE (Silverman bandwidth) is computed with numpy.
"""
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
FIG_DIR = ROOT / "figures"
FIG_DIR.mkdir(exist_ok=True)

BLUE, DARK, GREY, LIGHT_GREY = "#2F5D8A", "#1B3A57", "#6E6E6E", "#D9D9D9"
plt.rcParams.update({
    "figure.facecolor": "white", "axes.facecolor": "white", "savefig.facecolor": "white",
    "font.family": "DejaVu Sans", "font.size": 9, "axes.titlesize": 9.5, "axes.labelsize": 9,
    "xtick.labelsize": 8, "ytick.labelsize": 8, "axes.spines.top": False, "axes.spines.right": False,
    "axes.edgecolor": GREY, "axes.linewidth": 0.8, "axes.grid": True, "grid.color": "#EDEDED",
    "grid.linewidth": 0.6, "axes.axisbelow": True,
})

data = pd.read_csv(ROOT / "data" / "processed" / "analysis_dataset.csv")
eligible = data[data.model_eligible == 1].copy()
N_TEXT = f"n = {len(eligible):,} model-eligible team-games, NBA 2025-26 regular season"


def kde(values, grid):
    values = np.asarray(values, dtype=float)
    bandwidth = 0.9 * min(values.std(ddof=1), (np.percentile(values, 75) - np.percentile(values, 25)) / 1.34) * len(values) ** -0.2
    z = (grid[:, None] - values[None, :]) / bandwidth
    return np.exp(-0.5 * z ** 2).sum(axis=1) / (len(values) * bandwidth * np.sqrt(2 * np.pi))


def hist_panel(ax, column, title, xlabel, vline=None, decimals=2):
    x = eligible[column].dropna().to_numpy()
    edges = np.histogram_bin_edges(x, bins="fd")
    ax.hist(x, bins=edges, density=True, color=BLUE, alpha=0.55, edgecolor="white", linewidth=0.4)
    grid = np.linspace(x.min(), x.max(), 300)
    ax.plot(grid, kde(x, grid), color=DARK, linewidth=1.4)
    if vline is not None:
        ax.axvline(vline, color=GREY, linestyle="--", linewidth=1)
    ax.set_title(title, loc="left", fontweight="bold")
    ax.set_xlabel(xlabel)
    ax.set_ylabel("Density")
    ax.text(0.5, -0.36, f"mean {x.mean():.{decimals}f} | SD {x.std(ddof=1):.{decimals}f} | median {np.median(x):.{decimals}f}",
            transform=ax.transAxes, ha="center", va="top", fontsize=7, color="#333333")


def bar_panel(ax, series, title, xlabel, categories=None, rotate=0):
    counts = series.value_counts().sort_index()
    if categories is None and pd.api.types.is_integer_dtype(series):
        categories = list(range(int(series.min()), int(series.max()) + 1))  # keep empty integer levels visible
    if categories is not None:
        counts = counts.reindex(categories, fill_value=0)
    ax.bar([str(i).replace("Undetermined", "Undeter-\nmined") for i in counts.index], counts.values, color=BLUE, alpha=0.75, edgecolor="white", linewidth=0.4)
    for position, value in enumerate(counts.values):
        ax.text(position, value, f"{value:,}", ha="center", va="bottom", fontsize=7)
    ax.set_title(title, loc="left", fontweight="bold")
    ax.set_xlabel(xlabel)
    ax.set_ylabel("Number of team-games")
    ax.tick_params(axis="x", rotation=rotate)
    ax.margins(y=0.12)


def save(fig, name):
    fig.text(0.01, 0.005, N_TEXT, fontsize=7, color=GREY, ha="left", va="bottom")
    fig.savefig(FIG_DIR / f"{name}.png", dpi=300)
    fig.savefig(FIG_DIR / f"{name}.pdf")
    plt.close(fig)


# ---------------------------------------------------------------- Figure 1
fig = plt.figure(figsize=(7.2, 6.4))
grid_spec = fig.add_gridspec(2, 3, height_ratios=[1, 1.05], hspace=0.75, wspace=0.45)
hist_panel(fig.add_subplot(grid_spec[0, 0]), "est_ortg", "(a) Est. offensive rating", "Points per 100 est. poss.", decimals=1)
hist_panel(fig.add_subplot(grid_spec[0, 1]), "hhi", "(b) HHI", "HHI (0-1 scale)", decimals=3)
hist_panel(fig.add_subplot(grid_spec[0, 2]), "hhi_deviation", "(c) HHI deviation", "HHI - team season mean", vline=0, decimals=3)
ax = fig.add_subplot(grid_spec[1, :])
order = eligible.groupby("team_abbr").hhi.median().sort_values().index.tolist()
box = ax.boxplot([eligible.loc[eligible.team_abbr == team, "hhi"] for team in order], tick_labels=order, patch_artist=True, whis=1.5,
                 medianprops={"color": DARK, "linewidth": 1.2}, boxprops={"facecolor": BLUE, "alpha": 0.55, "edgecolor": GREY},
                 whiskerprops={"color": GREY}, capprops={"color": GREY}, flierprops={"marker": "o", "markersize": 2.5, "markerfacecolor": GREY, "markeredgecolor": "none"})
ax.set_title("(d) Distribution of game-level HHI by team (teams ordered by median)", loc="left", fontweight="bold")
ax.set_ylabel("HHI (0-1 scale)")
ax.set_xlabel("Team")
ax.tick_params(axis="x", labelsize=7, rotation=90)
save(fig, "fig1_outcome_and_concentration")

# ---------------------------------------------------------------- Figure 2
fig, axes = plt.subplots(2, 2, figsize=(7.2, 5.4))
fig.subplots_adjust(hspace=0.8, wspace=0.32, bottom=0.12)
hist_panel(axes[0, 0], "top1_fga_share", "(a) Top-1 FGA share", "Share of team FGA", decimals=3)
hist_panel(axes[0, 1], "top2_fga_share", "(b) Top-2 FGA share", "Share of team FGA", decimals=3)
bar_panel(axes[1, 0], eligible.n_shooters, "(c) Number of shooters (FGA > 0)", "Players with at least one FGA")
bar_panel(axes[1, 1], eligible.active_players, "(d) Active players", "Players with a row in the game log")
save(fig, "fig2_shot_distribution_measures")

# ---------------------------------------------------------------- Figure 3
fig, axes = plt.subplots(2, 3, figsize=(7.2, 5.8))
fig.subplots_adjust(hspace=0.85, wspace=0.55, bottom=0.12, top=0.94)
hist_panel(axes[0, 0], "three_point_attempt_rate", "(a) 3-point attempt rate", "3PA / FGA", decimals=3)
hist_panel(axes[0, 1], "assist_per_fga", "(b) Assists per FGA", "AST / FGA", decimals=3)
hist_panel(axes[0, 2], "offensive_rebound_rate", "(c) Off. rebound rate", "OREB / (OREB + opp. DREB)", decimals=3)
bar_panel(axes[1, 0], eligible.rest_days.astype(int), "(d) Rest days", "Days between games minus 1")
bar_panel(axes[1, 1], eligible.home_away, "(e) Home / away", "Venue role", categories=["Home", "Away", "Undetermined"])
bar_panel(axes[1, 2], eligible.is_overtime.map({0: "No", 1: "Yes"}), "(f) Overtime", "Game went to overtime", categories=["No", "Yes"])
save(fig, "fig3_context_and_style")

# ---------------------------------------------------------------- Supplementary figure: boxplots
variables = [("est_ortg", "Est. offensive rating"), ("est_possessions", "Est. possessions"), ("hhi", "HHI"),
             ("hhi_deviation", "HHI deviation"), ("top1_fga_share", "Top-1 FGA share"), ("top2_fga_share", "Top-2 FGA share"),
             ("three_point_attempt_rate", "3PA rate"), ("assist_per_fga", "Assists per FGA"), ("offensive_rebound_rate", "Offensive rebound rate")]
fig, axes = plt.subplots(3, 3, figsize=(7.2, 4.8))
fig.subplots_adjust(hspace=0.9, wspace=0.35)
for ax, (column, label) in zip(axes.flat, variables):
    ax.boxplot(eligible[column], orientation="horizontal", whis=1.5, patch_artist=True, widths=0.55,
               medianprops={"color": DARK, "linewidth": 1.2}, boxprops={"facecolor": BLUE, "alpha": 0.55, "edgecolor": GREY},
               whiskerprops={"color": GREY}, capprops={"color": GREY},
               flierprops={"marker": "o", "markersize": 2.5, "markerfacecolor": GREY, "markeredgecolor": "none"})
    ax.set_title(label, loc="left", fontweight="bold", fontsize=8.5)
    ax.set_yticks([])
    ax.grid(axis="y", visible=False)
save(fig, "figS1_boxplots_continuous")
print("figures written:", sorted(p.name for p in FIG_DIR.iterdir()))
