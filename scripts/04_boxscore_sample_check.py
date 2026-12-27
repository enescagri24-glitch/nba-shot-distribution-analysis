"""Step 4 - Cross-check 3 games against boxscoretraditionalv3 (DNP rows, exact minutes, starters).

Input : data/processed/player_game.csv, team_game.csv (game list is fixed below)
Output: data/raw/nba_stats/boxscore_sample/boxscoretraditionalv3_<game_id>.json (raw, never overwritten)
        results/boxscore_sample_check.md

Games: first game of season (contains a 0-minute player), a different double-overtime game (the first game is itself 2 OT),
and one of the 5 games with an undetermined home team. 3 requests, no retries.

Technical helper code written with AI assistance (Claude Code) - see README.
"""
import json
import time
from pathlib import Path

import pandas as pd
from nba_api.stats.endpoints import boxscoretraditionalv3

ROOT = Path(__file__).resolve().parent.parent
RAW_DIR = ROOT / "data" / "raw" / "nba_stats" / "boxscore_sample"
games = pd.read_csv(ROOT / "data" / "processed" / "games.csv", dtype={"game_id": str})
player = pd.read_csv(ROOT / "data" / "processed" / "player_game.csv", dtype={"game_id": str})

sample_ids = ["0022500001", games[(games.ot_periods == 2) & (games.game_id != "0022500001")].game_id.iloc[0], "0022500147"]
RAW_DIR.mkdir(parents=True, exist_ok=True)
lines = ["# Boxscore sample cross-check (scripts/04_boxscore_sample_check.py)", ""]
for index, game_id in enumerate(sample_ids):
    path = RAW_DIR / f"boxscoretraditionalv3_{game_id}.json"
    if not path.exists():
        if index:
            time.sleep(3)
        path.write_text(boxscoretraditionalv3.BoxScoreTraditionalV3(game_id=game_id, timeout=45)
                        .nba_response.get_json(), encoding="utf-8")
    box = json.loads(path.read_text())["boxScoreTraditional"]
    rows = []
    for side in ("homeTeam", "awayTeam"):
        for p in box[side]["players"]:
            rows.append({"team_id": box[side]["teamId"], "player_id": p["personId"], "comment": p.get("comment", ""),
                         "position": p.get("position", ""), "minutes": p["statistics"]["minutes"],
                         "pts": p["statistics"]["points"]})
    box_df = pd.DataFrame(rows)
    log_df = player[player.game_id == game_id]
    in_box_not_log = box_df[~box_df.player_id.isin(log_df.player_id)]
    in_log_not_box = log_df[~log_df.player_id.isin(box_df.player_id)]
    merged = box_df.merge(log_df[["player_id", "pts"]], on="player_id", suffixes=("_box", "_log"))
    lines += [f"## Game {game_id}",
              f"- boxscore players: {len(box_df)}; leaguegamelog players: {len(log_df)}",
              f"- in boxscore but not in leaguegamelog: {len(in_box_not_log)} "
              f"(comments: {in_box_not_log.comment.value_counts().to_dict()})",
              f"- in leaguegamelog but not in boxscore: {len(in_log_not_box)}",
              f"- points equal for matched players: {(merged.pts_box == merged.pts_log).all()} (n={len(merged)})",
              f"- starters flagged (position != ''): {(box_df.position != '').sum()}",
              f"- example minutes strings: {box_df.minutes.head(3).tolist()}", ""]
(ROOT / "results" / "boxscore_sample_check.md").write_text("\n".join(lines), encoding="utf-8")
print("\n".join(lines))
