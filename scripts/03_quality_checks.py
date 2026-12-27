"""Step 3 - Technical data quality checks on the processed tables.

Input : data/processed/{games,team_game,player_game}.csv
Output: tables/quality_checks.csv           (one row per check: id, status, detail)
        tables/missing_values_summary.csv   (missing / undefined / zero counts per column)
        results/data_quality_report.md      (readable summary)

Only reports; it never modifies data. No statistical analysis is performed.

Technical helper code written with AI assistance (Claude Code) - see README.
"""
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
PROCESSED = ROOT / "data" / "processed"

games = pd.read_csv(PROCESSED / "games.csv", dtype={"game_id": str})
team = pd.read_csv(PROCESSED / "team_game.csv", dtype={"game_id": str})
player = pd.read_csv(PROCESSED / "player_game.csv", dtype={"game_id": str})

checks = []


def record(check_id, passed, detail, info=False):
    status = "INFO" if info else ("PASS" if passed else "FAIL")
    checks.append({"check": check_id, "status": status, "detail": detail})


COUNT_STATS = ["fgm", "fga", "fg3m", "fg3a", "ftm", "fta", "oreb", "dreb", "reb",
               "ast", "stl", "blk", "tov", "pf", "pts"]

# 1. Sizes and coverage
record("1.1 table sizes", True,
       f"games {games.shape}, team_game {team.shape}, player_game {player.shape}", info=True)
record("1.2 date range", True, f"{games.game_date.min()} to {games.game_date.max()}", info=True)
record("1.3 season values", set(games.season) == {"2025-26"}, f"{sorted(set(games.season))}")
record("1.4 game_id prefix (002 = regular season)", set(games.game_id.str[:3]) == {"002"},
       f"prefixes: {games.game_id.str[:3].value_counts().to_dict()}")
sequence = games.game_id.str[-5:].astype(int)
record("1.5 game_id sequence 1..1230 contiguous", sequence.min() == 1 and sequence.max() == 1230
       and sequence.nunique() == 1230, f"min {sequence.min()}, max {sequence.max()}, n {sequence.nunique()}")
games_per_team = team.groupby("team_id").size()
record("1.6 30 teams x 82 games", len(games_per_team) == 30 and (games_per_team == 82).all(),
       f"teams {len(games_per_team)}, games per team min/max {games_per_team.min()}/{games_per_team.max()}")
home_counts = team[team.home_away == "Home"].groupby("team_id").size()
record("1.7 home games per team", True,
       f"min {home_counts.min()}, max {home_counts.max()} (5 undetermined-venue games excluded)", info=True)
record("1.8 distinct players", True, f"{player.player_id.nunique()} players, "
       f"{(player.groupby('player_id').team_id.nunique() > 1).sum()} appear for more than one team", info=True)

# 2. Duplicates and unique keys
record("2.1 games key (game_id) unique", games.game_id.is_unique, f"duplicates {games.game_id.duplicated().sum()}")
record("2.2 team_game key (game_id, team_id) unique", not team.duplicated(["game_id", "team_id"]).any(),
       f"duplicates {team.duplicated(['game_id', 'team_id']).sum()}")
record("2.3 player_game key (game_id, player_id) unique", not player.duplicated(["game_id", "player_id"]).any(),
       f"duplicates {player.duplicated(['game_id', 'player_id']).sum()}")
record("2.4 fully identical rows", not player.duplicated().any() and not team.duplicated().any(),
       f"player {player.duplicated().sum()}, team {team.duplicated().sum()}")

# 3. Cross-table matches
record("3.1 every game has exactly 2 team rows", (team.groupby("game_id").size() == 2).all(),
       f"{(team.groupby('game_id').size() != 2).sum()} games differ")
player_team_keys = set(zip(player.game_id, player.team_id))
team_keys = set(zip(team.game_id, team.team_id))
record("3.2 player (game, team) pairs all exist in team_game", player_team_keys <= team_keys,
       f"missing {len(player_team_keys - team_keys)}")
record("3.3 every team_game has player rows", team_keys <= player_team_keys,
       f"team-games without player rows {len(team_keys - player_team_keys)}")
players_per_team_game = player.groupby(["game_id", "team_id"]).size()
record("3.4 players per team-game", True,
       f"min {players_per_team_game.min()}, median {players_per_team_game.median():.0f}, max {players_per_team_game.max()}",
       info=True)
merged = games.merge(team[team.home_away.isin(["Home", "Undetermined"])].drop_duplicates("game_id"), on="game_id")
record("3.5 opponent_id is the other team in the same game",
       (team.merge(team, left_on=["game_id", "opponent_id"], right_on=["game_id", "team_id"])
        .eval("opponent_id_y == team_id_x")).all(), "self-join consistency")

# 4. Player vs team statistic consistency
player_sums = player.groupby(["game_id", "team_id"])[COUNT_STATS].sum().reset_index()
compare = team.merge(player_sums, on=["game_id", "team_id"], suffixes=("_team", "_player"))
rows = []
for stat in COUNT_STATS:
    if stat == "tov":
        continue  # handled separately below
    difference = (compare[f"{stat}_team"] - compare[f"{stat}_player"]).abs()
    rows.append((stat, int((difference != 0).sum()), int(difference.max())))
mismatches = [r for r in rows if r[1] > 0]
record("4.1 sum of player stats == team stats (14 count stats, all except tov)", not mismatches,
       "all equal" if not mismatches else f"mismatching (stat, n_rows, max_abs_diff): {mismatches}")
tov_gap = compare["tov_team"] - compare["tov_player"]
record("4.1b team tov >= sum of player tov (gap = turnovers not credited to a player)", (tov_gap >= 0).all(),
       f"gap distribution {tov_gap.value_counts().sort_index().to_dict()}; equal in {(tov_gap == 0).sum()} of {len(tov_gap)} team-games. "
       "Consistent with team turnovers being counted only in team totals (explanation not verified against NBA documentation).")
minutes_sum = player.groupby(["game_id", "team_id"]).minutes.sum().reset_index().merge(
    team[["game_id", "team_id", "minutes"]], on=["game_id", "team_id"], suffixes=("_player", "_team"))
minutes_diff = minutes_sum.minutes_player - minutes_sum.minutes_team
record("4.2 sum of player minutes vs team minutes (player minutes are rounded integers)", True,
       f"difference min/median/max {minutes_diff.min()}/{minutes_diff.median()}/{minutes_diff.max()}; "
       f"exactly equal in {(minutes_diff == 0).sum()} of {len(minutes_diff)} team-games", info=True)

# 5. Internal identities
record("5.1 pts = 2*fgm + fg3m + ftm (player)",
       (player.pts == 2 * player.fgm + player.fg3m + player.ftm).all(),
       f"violations {(player.pts != 2 * player.fgm + player.fg3m + player.ftm).sum()}")
record("5.2 pts = 2*fgm + fg3m + ftm (team)",
       (team.pts == 2 * team.fgm + team.fg3m + team.ftm).all(),
       f"violations {(team.pts != 2 * team.fgm + team.fg3m + team.ftm).sum()}")
record("5.3 reb = oreb + dreb (player, team)",
       (player.reb == player.oreb + player.dreb).all() and (team.reb == team.oreb + team.dreb).all(),
       f"violations player {(player.reb != player.oreb + player.dreb).sum()}, "
       f"team {(team.reb != team.oreb + team.dreb).sum()}")
record("5.4 fgm<=fga, fg3m<=fg3a, ftm<=fta, fg3m<=fgm, fg3a<=fga",
       ((player.fgm <= player.fga) & (player.fg3m <= player.fg3a) & (player.ftm <= player.fta)
        & (player.fg3m <= player.fgm) & (player.fg3a <= player.fga)).all(),
       "player table")
record("5.5 team plus_minus = pts - opponent_pts", (team.plus_minus == team.pts - team.opponent_pts).all(),
       f"violations {(team.plus_minus != team.pts - team.opponent_pts).sum()}")
record("5.6 win_loss agrees with points (no ties)",
       ((team.win_loss == "W") == (team.pts > team.opponent_pts)).all(),
       f"violations {((team.win_loss == 'W') != (team.pts > team.opponent_pts)).sum()}")
record("5.7 exactly one W and one L per game", (team.groupby("game_id").win_loss.apply(lambda s: sorted(s) == ["L", "W"])).all(), "")
record("5.8 games table points match team_game",
       (games.merge(team, left_on=["game_id", "home_team_id"], right_on=["game_id", "team_id"])
        .eval("home_pts == pts")).all(), "home_pts vs team_game.pts")

# 6. Overtime
ot_valid = (team.ot_periods >= 0) & (team.ot_periods == team.ot_periods.round())
record("6.1 team minutes imply integer OT periods (240 + 25*k)", ot_valid.all(),
       f"non-integer or negative: {(~ot_valid).sum()}")
record("6.2 overtime games", True,
       f"{games.is_overtime.sum()} of {len(games)} games; ot_periods distribution {games.ot_periods.value_counts().sort_index().to_dict()}",
       info=True)

# 7. DNP / minutes
record("7.1 player rows with minutes == 0", True, f"{(player.minutes == 0).sum()}", info=True)
zero_minute = player[player.minutes == 0]
record("7.1b zero-minute rows are not necessarily DNP", True,
       f"{(zero_minute[['fga','fta','reb','ast','stl','blk','tov','pf','pts']].sum(axis=1) > 0).sum()} of {len(zero_minute)} have a counting stat > 0, "
       f"{(zero_minute.plus_minus != 0).sum()} have plus_minus != 0 -> played < 1 minute, minutes rounded down to 0", info=True)
record("7.2 player rows with missing minutes", player.minutes.notna().all(), f"{player.minutes.isna().sum()}")
record("7.3 DNP records in source", True,
       "leaguegamelog lists only players who appeared; DNP / inactive players have NO row. "
       "Roster availability must be taken from another endpoint if ever needed.", info=True)
record("7.4 minutes range", True, f"min {player.minutes.min()}, max {player.minutes.max()}", info=True)

# 8. Missing / undefined / zero values
missing_rows = []
for table_name, table in [("player_game", player), ("team_game", team), ("games", games)]:
    for column in table.columns:
        n_missing = int(table[column].isna().sum())
        n_zero = int((table[column] == 0).sum()) if pd.api.types.is_numeric_dtype(table[column]) else np.nan
        missing_rows.append({"table": table_name, "column": column, "dtype": str(table[column].dtype),
                             "n_missing": n_missing, "n_zero": n_zero})
missing_df = pd.DataFrame(missing_rows)
missing_df.to_csv(ROOT / "tables" / "missing_values_summary.csv", index=False)
with_missing = missing_df[missing_df.n_missing > 0]
record("8.1 columns with missing values", True,
       "; ".join(f"{r.table}.{r.column}={r.n_missing}" for r in with_missing.itertuples()), info=True)
for percent_col, attempts_col in [("fg_pct", "fga"), ("fg3_pct", "fg3a"), ("ft_pct", "fta")]:
    for table_name, table in [("player_game", player), ("team_game", team)]:
        undefined = table[percent_col].isna()
        ok = (undefined == (table[attempts_col] == 0)).all()
        record(f"8.2 {table_name}.{percent_col} missing exactly when {attempts_col} == 0", ok,
               f"missing {undefined.sum()}, attempts==0 {(table[attempts_col] == 0).sum()} "
               "(undefined ratio, not a true zero)")

# 9. Sample-size and variable-type feasibility (descriptive only)
categorical = ["team_abbr", "opponent_abbr", "home_away", "win_loss", "is_overtime"]
record("9.1 observations >= 200 and variables >= 10", len(team) >= 200 and team.shape[1] >= 10,
       f"team_game {team.shape}, player_game {player.shape}, games {games.shape}", info=True)
record("9.2 categorical candidates", True,
       "; ".join(f"{c}: {team[c].nunique()} levels" for c in categorical) + " (team_game)", info=True)

result = pd.DataFrame(checks)
result.to_csv(ROOT / "tables" / "quality_checks.csv", index=False)

lines = ["# Data quality report (auto-generated by scripts/03_quality_checks.py)", "",
         f"PASS {sum(result.status == 'PASS')} | FAIL {sum(result.status == 'FAIL')} | INFO {sum(result.status == 'INFO')}", "",
         "| Check | Status | Detail |", "|---|---|---|"]
for row in result.itertuples():
    lines.append(f"| {row.check} | {row.status} | {str(row.detail).replace('|', '/')} |")
(ROOT / "results" / "data_quality_report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
print("\n".join(lines))
