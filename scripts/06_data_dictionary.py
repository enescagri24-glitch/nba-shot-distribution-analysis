"""Step 6 (extended in Part 3) - Build the data dictionary and check it covers every column.

Input : data/processed/{games,team_game,player_game,analysis_dataset}.csv
Output: tables/data_dictionary.csv

Technical helper code written with AI assistance (Claude Code) - see README.
"""
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
NBA = "NBA Stats leaguegamelog"
NBA_FIELD = "NBA Stats leaguegamelog (renamed)"
DER = "Derived (scripts/02_build_tables.py)"
DER3 = "Derived (scripts/09_build_analysis_dataset.py)"
NEEDS = "Undefined only if the denominator is 0 (never happens in this data)"
PCT_MISSING = "Undefined ratio: missing exactly when attempts == 0 (not a true zero)"
NONE = "No missing values"

# variable: (tables, description, unit, source, raw/derived, missing value meaning)
D = {
    "game_id": ("G,T,P", "NBA game identifier; '002' prefix = regular season; last 5 digits = game sequence", "text id", NBA_FIELD, "Raw", NONE),
    "season": ("G,T,P", "Season label", "text", DER, "Derived", NONE),
    "season_id": ("T,P", "NBA season code (22025 = regular season starting 2025)", "text/int code", NBA_FIELD, "Raw", NONE),
    "season_type": ("G", "Season phase (constant here)", "category", DER, "Derived", NONE),
    "game_type_prefix": ("G", "First 3 characters of game_id ('002' = regular season)", "text", DER, "Derived", NONE),
    "game_date": ("G,T,P", "Game date (as given by source; ET calendar date)", "YYYY-MM-DD", NBA_FIELD, "Raw", NONE),
    "matchup": ("T,P", "Source matchup string: 'TEAM vs. OPP' = home, 'TEAM @ OPP' = away", "text", NBA_FIELD, "Raw", NONE),
    "home_away": ("T,P", "Home / Away / Undetermined (5 games where both teams are listed with '@')", "category", DER, "Derived", "'Undetermined' = venue role not recoverable from source (not guessed)"),
    "home_away_determined": ("G,T", "1 if a home team could be identified, 0 for the 5 undetermined games", "0/1 flag", DER, "Derived", NONE),
    "team_id": ("T,P", "NBA team identifier", "int id", NBA_FIELD, "Raw", NONE),
    "team_abbr": ("T,P", "Team abbreviation", "text", NBA_FIELD, "Raw", NONE),
    "team_name": ("T,P", "Team full name", "text", NBA_FIELD, "Raw", NONE),
    "opponent_id": ("T,P", "Team ID of the opponent in the same game", "int id", DER, "Derived", NONE),
    "opponent_abbr": ("T,P", "Opponent abbreviation", "text", DER, "Derived", NONE),
    "opponent_name": ("T", "Opponent full name", "text", DER, "Derived", NONE),
    "opponent_pts": ("T", "Points scored by the opponent in the same game", "points", DER, "Derived", NONE),
    "home_team_id": ("G", "Team ID in the home slot (arbitrary lower team_id if home_away_determined = 0)", "int id", DER, "Derived", NONE),
    "home_team_abbr": ("G", "Home-slot team abbreviation", "text", DER, "Derived", NONE),
    "home_team_name": ("G", "Home-slot team name", "text", DER, "Derived", NONE),
    "away_team_id": ("G", "Team ID in the away slot", "int id", DER, "Derived", NONE),
    "away_team_abbr": ("G", "Away-slot team abbreviation", "text", DER, "Derived", NONE),
    "away_team_name": ("G", "Away-slot team name", "text", DER, "Derived", NONE),
    "home_pts": ("G", "Points of the home-slot team", "points", DER, "Derived", NONE),
    "away_pts": ("G", "Points of the away-slot team", "points", DER, "Derived", NONE),
    "home_win_loss": ("G", "W/L of the home-slot team", "category W/L", DER, "Derived", NONE),
    "player_id": ("P", "NBA player identifier", "int id", NBA_FIELD, "Raw", NONE),
    "player_name": ("P", "Player name (as spelled by NBA Stats)", "text", NBA_FIELD, "Raw", NONE),
    "win_loss": ("T,P", "Result for the player's/team's side (W/L)", "category W/L", NBA_FIELD, "Raw", NONE),
    "minutes": ("T,P", "Minutes played. Player: integer-rounded minutes. Team: total player-minutes (240 + 25 per OT period)", "minutes", NBA_FIELD, "Raw", "0 = played < 1 minute (rounded), not necessarily DNP; DNP players have no row"),
    "team_minutes": ("G", "Team minutes of the home-slot row (240 + 25*ot_periods)", "minutes", DER, "Derived", NONE),
    "fgm": ("T,P", "Field goals made", "count", NBA_FIELD, "Raw", NONE),
    "fga": ("T,P", "Field goals attempted", "count", NBA_FIELD, "Raw", NONE),
    "fg_pct": ("T,P", "Field goal percentage (fgm/fga)", "proportion 0-1", NBA_FIELD, "Raw", PCT_MISSING),
    "fg3m": ("T,P", "Three-pointers made (source name FG3M; '3PM')", "count", NBA_FIELD, "Raw", NONE),
    "fg3a": ("T,P", "Three-pointers attempted ('3PA')", "count", NBA_FIELD, "Raw", NONE),
    "fg3_pct": ("T,P", "Three-point percentage", "proportion 0-1", NBA_FIELD, "Raw", PCT_MISSING),
    "ftm": ("T,P", "Free throws made", "count", NBA_FIELD, "Raw", NONE),
    "fta": ("T,P", "Free throws attempted", "count", NBA_FIELD, "Raw", NONE),
    "ft_pct": ("T,P", "Free throw percentage", "proportion 0-1", NBA_FIELD, "Raw", PCT_MISSING),
    "oreb": ("T,P", "Offensive rebounds", "count", NBA_FIELD, "Raw", NONE),
    "dreb": ("T,P", "Defensive rebounds", "count", NBA_FIELD, "Raw", NONE),
    "reb": ("T,P", "Total rebounds (= oreb + dreb, verified)", "count", NBA_FIELD, "Raw", NONE),
    "ast": ("T,P", "Assists (box-score assists)", "count", NBA_FIELD, "Raw", NONE),
    "stl": ("T,P", "Steals", "count", NBA_FIELD, "Raw", NONE),
    "blk": ("T,P", "Blocks", "count", NBA_FIELD, "Raw", NONE),
    "tov": ("T,P", "Turnovers (team value >= sum of player values; see quality report 4.1b)", "count", NBA_FIELD, "Raw", NONE),
    "pf": ("T,P", "Personal fouls", "count", NBA_FIELD, "Raw", NONE),
    "pts": ("T,P", "Points", "points", NBA_FIELD, "Raw", NONE),
    "plus_minus": ("T,P", "Plus/minus (team: pts - opponent_pts, verified; player: team margin while on court)", "points", NBA_FIELD, "Raw", NONE),
    "fantasy_pts": ("P", "NBA.com fantasy points (source-defined formula; of little statistical interest)", "points", NBA_FIELD, "Raw", NONE),
    "video_available": ("T,P", "NBA.com video-availability flag (administrative, not performance)", "0/1 flag", NBA_FIELD, "Raw", NONE),
    "ot_periods": ("G,T,P", "Number of overtime periods = (team minutes - 240) / 25", "periods", DER, "Derived", NONE),
    "is_overtime": ("G,T,P", "1 if the game went to overtime", "0/1 flag", DER, "Derived", NONE),
    # ---- Part 3: analysis_dataset.csv (A) ----
    "model_eligible": ("A", "1 if neither team of the game has an undefined rest_days / opponent_rest_days (both team rows of a game get the same value); 0 for the 16 games containing a season opener", "0/1 flag", DER3, "Derived", NONE),
    "opponent_dreb": ("A", "Defensive rebounds of the opponent in the same game (needed for offensive_rebound_rate)", "count", DER3, "Derived", NONE),
    "est_possessions": ("A", "Estimated possessions = fga - oreb + tov + 0.44 * fta (team-level columns; course-project proxy, not an official NBA figure)", "possessions", DER3, "Derived", NEEDS),
    "est_ortg": ("A", "Estimated Offensive Rating = 100 * pts / est_possessions (NOT the official NBA Offensive Rating)", "points per 100 est. possessions", DER3, "Derived", NEEDS),
    "hhi": ("A", "Herfindahl-Hirschman index of the team's FGA shares across its players in the game = sum_i (fga_i / team_fga)^2", "index, range [1/k, 1]", DER3, "Derived", NEEDS),
    "mean_team_hhi": ("A", "Equal-weight mean of the team's game-level HHI over all 82 games (full season; RETROSPECTIVE descriptive use only)", "index", DER3, "Derived", NONE),
    "hhi_deviation": ("A", "hhi - mean_team_hhi (full-season centering; retrospective descriptive only; prediction stages must use training-only centering)", "index difference", DER3, "Derived", NONE),
    "top1_fga_share": ("A", "Largest individual FGA share in the team-game = max_i (fga_i / team_fga)", "proportion 0-1", DER3, "Derived", NEEDS),
    "top2_fga_share": ("A", "Sum of the two largest individual FGA shares", "proportion 0-1", DER3, "Derived", NEEDS),
    "n_shooters": ("A", "Number of players with fga > 0 in the team-game", "count", DER3, "Derived", NONE),
    "active_players": ("A", "Number of player rows of the team in the game log (includes players with rounded minutes = 0; DNP players have no row)", "count", DER3, "Derived", NONE),
    "three_point_attempt_rate": ("A", "fg3a / fga (team level)", "proportion 0-1", DER3, "Derived", NEEDS),
    "assist_per_fga": ("A", "ast / fga (team level; box-score assists)", "ratio", DER3, "Derived", NEEDS),
    "offensive_rebound_rate": ("A", "oreb / (oreb + opponent_dreb)", "proportion 0-1", DER3, "Derived", NEEDS),
    "rest_days": ("A", "Calendar days since the team's previous game minus 1 (back-to-back = 0)", "days", DER3, "Derived", "Empty for the team's first game of the season (no previous game in the data); not imputed"),
    "opponent_rest_days": ("A", "rest_days of the opponent in the same game", "days", DER3, "Derived", "Empty when the opponent plays its season opener; not imputed"),
}

rows, seen = [], set()
TABLES = [("games", "G"), ("team_game", "T"), ("player_game", "P"), ("analysis_dataset", "A")]
frames = {label: pd.read_csv(ROOT / "data" / "processed" / f"{name}.csv", dtype={"game_id": str}) for name, label in TABLES}
presence = {}  # the "tables" column is computed from the real columns, not typed by hand
for label, frame in frames.items():
    for column in frame.columns:
        assert column in D, f"undocumented column in table {label}: {column}"
        presence.setdefault(column, []).append(label)
for table_name, label in TABLES:
    frame = frames[label]
    for column in frame.columns:
        if column not in seen:
            seen.add(column)
            tables = ",".join(presence[column])
            _, desc, unit, source, kind, missing = D[column]
            rows.append({"variable": column, "tables": tables, "description": desc, "data_type": str(frame[column].dtype),
                         "unit": unit, "source": source, "raw_or_derived": kind, "missing_value_meaning": missing})
unused = set(D) - seen
assert not unused, f"documented but absent: {unused}"
pd.DataFrame(rows).to_csv(ROOT / "tables" / "data_dictionary.csv", index=False)
print(f"data dictionary written: {len(rows)} variables (G=games, T=team_game, P=player_game, A=analysis_dataset)")
