"""Step 2 - Build the three base tables from the raw NBA Stats game logs.

Input : data/raw/nba_stats/leaguegamelog_player_2025-26_regular_season.json
        data/raw/nba_stats/leaguegamelog_team_2025-26_regular_season.json
Output: data/processed/games.csv        (1 row per game)
        data/processed/team_game.csv    (1 row per team per game)
        data/processed/player_game.csv  (1 row per player per game played)

Rules: no rows are dropped, no values are imputed or changed. Original columns
are only renamed (snake_case). Derived columns are listed in the data
dictionary (scripts/03_data_dictionary.py).

Technical helper code written with AI assistance (Claude Code) - see README.
"""
import json
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
RAW_DIR = ROOT / "data" / "raw" / "nba_stats"
OUT_DIR = ROOT / "data" / "processed"

RENAME = {
    "SEASON_ID": "season_id", "PLAYER_ID": "player_id", "PLAYER_NAME": "player_name",
    "TEAM_ID": "team_id", "TEAM_ABBREVIATION": "team_abbr", "TEAM_NAME": "team_name",
    "GAME_ID": "game_id", "GAME_DATE": "game_date", "MATCHUP": "matchup", "WL": "win_loss",
    "MIN": "minutes", "FGM": "fgm", "FGA": "fga", "FG_PCT": "fg_pct",
    "FG3M": "fg3m", "FG3A": "fg3a", "FG3_PCT": "fg3_pct", "FTM": "ftm", "FTA": "fta",
    "FT_PCT": "ft_pct", "OREB": "oreb", "DREB": "dreb", "REB": "reb", "AST": "ast",
    "STL": "stl", "BLK": "blk", "TOV": "tov", "PF": "pf", "PTS": "pts",
    "PLUS_MINUS": "plus_minus", "FANTASY_PTS": "fantasy_pts",
    "VIDEO_AVAILABLE": "video_available",
}


def load_raw(kind):
    raw = json.loads((RAW_DIR / f"leaguegamelog_{kind}_2025-26_regular_season.json").read_text())
    result_set = raw["resultSets"][0]
    return pd.DataFrame(result_set["rowSet"], columns=result_set["headers"]).rename(columns=RENAME)


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    team = load_raw("team")
    player = load_raw("player")

    # Season label and home/away from the matchup string ("OKC vs. HOU" = home, "LAL @ GSW" = away).
    team["season"] = "2025-26"
    team["home_away"] = team["matchup"].map(lambda m: "Home" if " vs. " in m else "Away")
    # 5 games list BOTH teams with "@": the home team cannot be determined from this source
    # (possibly neutral-site games, not verified). They are flagged, never guessed.
    has_home_row = team.groupby("game_id")["home_away"].transform(lambda s: (s == "Home").any())
    team["home_away_determined"] = has_home_row.astype(int)
    team.loc[~has_home_row, "home_away"] = "Undetermined"
    # Overtime periods: a regulation team total is 240 player-minutes, every OT adds 25.
    team["ot_periods"] = (team["minutes"] - 240) / 25
    team["is_overtime"] = (team["ot_periods"] > 0).astype(int)

    # Attach opponent info by self-joining the two team rows of every game.
    opponent = team[["game_id", "team_id", "team_abbr", "team_name", "pts"]].rename(
        columns={"team_id": "opponent_id", "team_abbr": "opponent_abbr",
                 "team_name": "opponent_name", "pts": "opponent_pts"})
    team = team.merge(opponent, on="game_id")
    team = team[team["team_id"] != team["opponent_id"]].copy()

    # Games table: one row per game, home team first.
    # For undetermined games the "home" slot is filled arbitrarily with the lower team_id
    # (see home_away_determined = 0); do not interpret it as a home team.
    slot_home = (team["home_away"] == "Home") | (
        (team["home_away"] == "Undetermined") & (team["team_id"] < team["opponent_id"]))
    home = team[slot_home].set_index("game_id")
    away = team[~slot_home].set_index("game_id")
    games = pd.DataFrame({
        "season": home["season"], "game_date": home["game_date"],
        "home_team_id": home["team_id"], "home_team_abbr": home["team_abbr"],
        "home_team_name": home["team_name"], "away_team_id": away["team_id"],
        "away_team_abbr": away["team_abbr"], "away_team_name": away["team_name"],
        "home_pts": home["pts"], "away_pts": away["pts"],
        "home_win_loss": home["win_loss"], "ot_periods": home["ot_periods"],
        "is_overtime": home["is_overtime"], "team_minutes": home["minutes"],
        "home_away_determined": home["home_away_determined"],
    }).reset_index()
    games["season_type"] = "Regular Season"
    games["game_type_prefix"] = games["game_id"].str[:3]  # '002' = regular season

    game_context = games[["game_id", "season", "ot_periods", "is_overtime"]]
    team_out = team.drop(columns=["season", "ot_periods", "is_overtime"]).merge(game_context, on="game_id")
    player_out = player.merge(
        team[["game_id", "team_id", "home_away", "opponent_id", "opponent_abbr"]],
        on=["game_id", "team_id"], how="left", validate="many_to_one",
    ).merge(game_context, on="game_id", how="left", validate="many_to_one")

    games.sort_values(["game_date", "game_id"]).to_csv(OUT_DIR / "games.csv", index=False)
    team_out.sort_values(["game_date", "game_id", "home_away"]).to_csv(OUT_DIR / "team_game.csv", index=False)
    player_out.sort_values(["game_date", "game_id", "team_id", "player_id"]).to_csv(
        OUT_DIR / "player_game.csv", index=False)
    print("games", games.shape, "| team_game", team_out.shape, "| player_game", player_out.shape)


if __name__ == "__main__":
    main()
