"""Step 9 (Part 3) - Build the team-game analysis dataset and validate every derived variable.

AI-assisted code (Claude Code, Anthropic), written under the author's direction - see the repository README (AI use and contributions).

Input : data/processed/team_game.csv, data/processed/player_game.csv (read only)
Output: data/processed/analysis_dataset.csv   (2460 rows = one per team-game)
        tables/feature_validation.csv         (one row per mathematical check)

No relationship between the dependent variable and explanatory variables is computed.
Nothing is imputed: undefined Rest Days stay empty. Full-season team means
(mean_team_hhi, hhi_deviation) are RETROSPECTIVE DESCRIPTIVE quantities only; prediction
stages must use training-only centering.
"""
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
PROCESSED = ROOT / "data" / "processed"
TOL = 1e-12

team = pd.read_csv(PROCESSED / "team_game.csv", dtype={"game_id": str}, parse_dates=["game_date"])
player = pd.read_csv(PROCESSED / "player_game.csv", dtype={"game_id": str})
n_team_rows = len(team)

# ---------------------------------------------------------------- player FGA shares
keys = ["game_id", "team_id"]
player = player.merge(team[keys + ["fga"]].rename(columns={"fga": "team_fga"}), on=keys, how="left", validate="many_to_one")
player["fga_share"] = player["fga"] / player["team_fga"]
player["fga_share_squared"] = player["fga_share"] ** 2

shares = player.groupby(keys)
per_team_game = pd.DataFrame({
    "share_sum": shares["fga_share"].sum(),
    "hhi": shares["fga_share_squared"].sum(),
    "n_shooters": shares["fga"].apply(lambda s: int((s > 0).sum())),
    "active_players": shares["player_id"].size(),
    "top1_fga_share": shares["fga_share"].max(),
    "top2_fga_share": shares["fga_share"].apply(lambda s: float(s.nlargest(2).sum())),
}).reset_index()

data = team.merge(per_team_game, on=keys, how="left", validate="one_to_one")

# ---------------------------------------------------------------- possessions and rating
data["est_possessions"] = data["fga"] - data["oreb"] + data["tov"] + 0.44 * data["fta"]
data["est_ortg"] = 100 * data["pts"] / data["est_possessions"]

# ---------------------------------------------------------------- team mean HHI, deviation (retrospective)
data["mean_team_hhi"] = data.groupby("team_id")["hhi"].transform("mean")
data["hhi_deviation"] = data["hhi"] - data["mean_team_hhi"]

# ---------------------------------------------------------------- style variables
data["three_point_attempt_rate"] = data["fg3a"] / data["fga"]
data["assist_per_fga"] = data["ast"] / data["fga"]
opponent_dreb = data[["game_id", "team_id", "dreb"]].rename(columns={"team_id": "opponent_id", "dreb": "opponent_dreb"})
data = data.merge(opponent_dreb, on=["game_id", "opponent_id"], how="left", validate="one_to_one")
data["offensive_rebound_rate"] = data["oreb"] / (data["oreb"] + data["opponent_dreb"])

# ---------------------------------------------------------------- rest days (calendar days between games - 1)
data = data.sort_values(["team_id", "game_date", "game_id"]).reset_index(drop=True)
data["rest_days"] = (data.groupby("team_id")["game_date"].diff().dt.days - 1)
opponent_rest = data[["game_id", "team_id", "rest_days"]].rename(
    columns={"team_id": "opponent_id", "rest_days": "opponent_rest_days"})
data = data.merge(opponent_rest, on=["game_id", "opponent_id"], how="left", validate="one_to_one")

# ---------------------------------------------------------------- model eligibility
# A game is excluded (both team rows) if either row has an undefined rest_days / opponent_rest_days.
undefined_rest = data["rest_days"].isna() | data["opponent_rest_days"].isna()
game_has_undefined = undefined_rest.groupby(data["game_id"]).transform("any")
data["model_eligible"] = (~game_has_undefined).astype(int)

# ---------------------------------------------------------------- output table
columns = [
    "game_id", "game_date", "team_id", "team_abbr", "opponent_id", "opponent_abbr", "home_away",
    "is_overtime", "ot_periods", "home_away_determined", "model_eligible",
    # raw components needed to reproduce the derived variables
    "pts", "fga", "fta", "oreb", "tov", "fg3a", "ast", "dreb", "opponent_dreb", "opponent_pts",
    # derived variables
    "est_possessions", "est_ortg", "hhi", "mean_team_hhi", "hhi_deviation", "top1_fga_share",
    "top2_fga_share", "n_shooters", "active_players", "three_point_attempt_rate", "assist_per_fga",
    "offensive_rebound_rate", "rest_days", "opponent_rest_days",
]
analysis = data[columns].sort_values(["game_date", "game_id", "team_id"]).reset_index(drop=True)
analysis["game_date"] = analysis["game_date"].dt.strftime("%Y-%m-%d")
analysis.to_csv(PROCESSED / "analysis_dataset.csv", index=False)

# ================================================================ validation
checks = []


def record(name, passed, detail, info=False):
    checks.append({"check": name, "status": "INFO" if info else ("PASS" if passed else "FAIL"), "detail": detail})


record("V01 player FGA shares sum to 1 per team-game", per_team_game.share_sum.sub(1).abs().max() < TOL,
       f"max |sum - 1| = {per_team_game.share_sum.sub(1).abs().max():.2e} over {len(per_team_game)} team-games")
record("V02 0 < HHI <= 1", bool(((analysis.hhi > 0) & (analysis.hhi <= 1 + TOL)).all()),
       f"HHI range [{analysis.hhi.min():.4f}, {analysis.hhi.max():.4f}]")
record("V03 HHI >= 1 / n_shooters", bool((analysis.hhi >= 1 / analysis.n_shooters - TOL).all()),
       f"min(HHI - 1/k) = {(analysis.hhi - 1 / analysis.n_shooters).min():.2e}")
record("V04 top1 <= top2 <= 1 (and top1 >= 1/n_shooters)",
       bool(((analysis.top1_fga_share <= analysis.top2_fga_share + TOL) & (analysis.top2_fga_share <= 1 + TOL)
             & (analysis.top1_fga_share >= 1 / analysis.n_shooters - TOL)).all()),
       f"top1 [{analysis.top1_fga_share.min():.4f}, {analysis.top1_fga_share.max():.4f}], "
       f"top2 [{analysis.top2_fga_share.min():.4f}, {analysis.top2_fga_share.max():.4f}]")
record("V05 n_shooters <= active_players", bool((analysis.n_shooters <= analysis.active_players).all()),
       f"max gap n_shooters - active_players = {(analysis.n_shooters - analysis.active_players).max()}")
record("V06 estimated possessions > 0", bool((analysis.est_possessions > 0).all()),
       f"min = {analysis.est_possessions.min():.2f}")
record("V07 estimated ORtg finite for all rows", bool(np.isfinite(analysis.est_ortg).all()),
       f"non-finite = {(~np.isfinite(analysis.est_ortg)).sum()}")
record("V08 team-level mean of hhi_deviation = 0 (full descriptive sample)",
       analysis.groupby("team_id").hhi_deviation.mean().abs().max() < 1e-12,
       f"max |team mean| = {analysis.groupby('team_id').hhi_deviation.mean().abs().max():.2e}")
defined_rest = analysis.rest_days.dropna()
record("V09 rest_days >= 0 when defined and integer-valued", bool((defined_rest >= 0).all() and (defined_rest % 1 == 0).all()),
       f"defined {len(defined_rest)}, min {defined_rest.min():.0f}, max {defined_rest.max():.0f}; "
       f"undefined rest_days {analysis.rest_days.isna().sum()}, undefined opponent_rest_days {analysis.opponent_rest_days.isna().sum()}")
record("V10 unique (game_id, team_id) keys", not analysis.duplicated(["game_id", "team_id"]).any(),
       f"duplicates {analysis.duplicated(['game_id', 'team_id']).sum()}")
record("V11 no row multiplication / loss", len(analysis) == n_team_rows == 2460,
       f"team_game rows {n_team_rows}, analysis rows {len(analysis)}")
opponent_view = analysis.merge(analysis, left_on=["game_id", "opponent_id"], right_on=["game_id", "team_id"],
                               suffixes=("", "_opp"), validate="one_to_one")
record("V12 opponent-side matching integrity",
       bool(len(opponent_view) == len(analysis) and (opponent_view.opponent_id_opp == opponent_view.team_id).all()
            and (opponent_view.opponent_pts == opponent_view.pts_opp).all()
            and (opponent_view.opponent_dreb == opponent_view.dreb_opp).all()
            and (opponent_view.opponent_rest_days.fillna(-1) == opponent_view.rest_days_opp.fillna(-1)).all()),
       "opponent's opponent_id = own team_id; opponent_pts, opponent_dreb, opponent_rest_days equal the opponent row's values")
numeric = analysis.select_dtypes("number")
record("V13 no infinite values in any numeric column", not np.isinf(numeric).any().any(),
       f"infinite cells {int(np.isinf(numeric).sum().sum())}")
missing = analysis.isna().sum()
missing = missing[missing > 0]
record("V14 missing values only in rest_days / opponent_rest_days", set(missing.index) <= {"rest_days", "opponent_rest_days"},
       "; ".join(f"{k}={v}" for k, v in missing.items()))
rates = ["three_point_attempt_rate", "offensive_rebound_rate", "top1_fga_share", "top2_fga_share", "hhi"]
record("V15 rate variables inside [0, 1]", bool(((analysis[rates] >= 0) & (analysis[rates] <= 1 + TOL)).all().all()),
       "; ".join(f"{c} [{analysis[c].min():.3f}, {analysis[c].max():.3f}]" for c in rates))
record("V16 assist_per_fga >= 0 and counts non-negative", bool((analysis.assist_per_fga >= 0).all() and (analysis.active_players >= 1).all()),
       f"assist_per_fga [{analysis.assist_per_fga.min():.3f}, {analysis.assist_per_fga.max():.3f}]")
record("V17 ORtg recomputes from raw components (same formula, re-evaluated from the saved raw columns)",
       bool(np.allclose(analysis.est_ortg, 100 * analysis.pts / (analysis.fga - analysis.oreb + analysis.tov + 0.44 * analysis.fta), rtol=0, atol=1e-9)),
       "max abs difference < 1e-9")
check_player_sum = player.groupby(keys).fga.sum().reset_index().merge(team[keys + ["fga"]], on=keys, suffixes=("_player", "_team"))
record("V18 sum of player FGA equals team FGA (denominator of shares)", bool((check_player_sum.fga_player == check_player_sum.fga_team).all()),
       f"mismatching team-games {(check_player_sum.fga_player != check_player_sum.fga_team).sum()}")

# Eligibility reconciliation against the expected design (16 games / 32 team-games / 2428 eligible)
excluded = analysis[analysis.model_eligible == 0]
games_excluded = excluded.game_id.nunique()
openers_per_excluded_game = excluded.groupby("game_id").apply(lambda g: int(g.rest_days.isna().sum()), include_groups=False)
record("V19 eligibility: excluded games / team-games / eligible rows = 16 / 32 / 2428 (expected)",
       games_excluded == 16 and len(excluded) == 32 and int(analysis.model_eligible.sum()) == 2428,
       f"excluded games {games_excluded}, excluded team-games {len(excluded)}, eligible {int(analysis.model_eligible.sum())}; "
       f"excluded games with 2 season-opening teams: {(openers_per_excluded_game == 2).sum()}, with 1: {(openers_per_excluded_game == 1).sum()}")
both_rows_out = analysis.groupby("game_id").model_eligible.nunique().eq(1).all()
record("V20 both team rows of a game share the same model_eligible value", bool(both_rows_out), "")
record("V21 home_away 'Undetermined' kept as its own category (not recoded)",
       set(analysis.home_away) == {"Home", "Away", "Undetermined"} and (analysis.home_away == "Undetermined").sum() == 10,
       f"{analysis.home_away.value_counts().to_dict()}")
undetermined_eligible = analysis[(analysis.home_away == "Undetermined")].model_eligible.value_counts().to_dict()
record("V22 Undetermined rows by model_eligible", True, f"{undetermined_eligible}", info=True)

result = pd.DataFrame(checks)
(ROOT / "tables").mkdir(exist_ok=True)
result.to_csv(ROOT / "tables" / "feature_validation.csv", index=False)
print(f"analysis_dataset: {analysis.shape}; eligible {int(analysis.model_eligible.sum())}")
print(result.to_string(max_colwidth=150))
