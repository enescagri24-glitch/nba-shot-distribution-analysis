"""Step 1 - Acquire NBA 2025-26 Regular Season game logs from stats.nba.com.

Input : none (network). Uses nba_api (pinned in requirements.txt).
Output: data/raw/nba_stats/leaguegamelog_player_2025-26_regular_season.json
        data/raw/nba_stats/leaguegamelog_team_2025-26_regular_season.json
        data/raw/nba_stats/acquisition_log.jsonl   (one line per request)

Design: exactly 2 requests, 45 s timeout, no automatic retry, no header
tricks. Raw responses are saved unchanged and an existing raw file is never
overwritten (delete it by hand if you really want to re-download).

Technical helper code written with AI assistance (Claude Code) - see README.
"""
import json
import time
from datetime import datetime, timezone
from pathlib import Path

from nba_api.stats.endpoints import leaguegamelog

SEASON = "2025-26"
SEASON_TYPE = "Regular Season"
TIMEOUT_SECONDS = 45
PAUSE_SECONDS = 3

RAW_DIR = Path(__file__).resolve().parent.parent / "data" / "raw" / "nba_stats"
LOG_PATH = RAW_DIR / "acquisition_log.jsonl"

REQUESTS = [
    ("P", "leaguegamelog_player_2025-26_regular_season.json"),
    ("T", "leaguegamelog_team_2025-26_regular_season.json"),
]


def main():
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    for index, (player_or_team, file_name) in enumerate(REQUESTS):
        out_path = RAW_DIR / file_name
        if out_path.exists():
            print(f"SKIP (already exists, not overwritten): {out_path.name}")
            continue
        if index > 0:
            time.sleep(PAUSE_SECONDS)
        requested_at = datetime.now(timezone.utc).isoformat(timespec="seconds")
        endpoint = leaguegamelog.LeagueGameLog(
            season=SEASON,
            season_type_all_star=SEASON_TYPE,
            player_or_team_abbreviation=player_or_team,
            timeout=TIMEOUT_SECONDS,
        )
        raw_text = endpoint.nba_response.get_json()
        out_path.write_text(raw_text, encoding="utf-8")
        n_rows = len(json.loads(raw_text)["resultSets"][0]["rowSet"])
        record = {
            "requested_at_utc": requested_at,
            "endpoint": "leaguegamelog",
            "url": endpoint.nba_response.get_url(),
            "file": file_name,
            "rows": n_rows,
        }
        with LOG_PATH.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(record) + "\n")
        print(f"OK {file_name}: {n_rows} rows")


if __name__ == "__main__":
    main()
