# data/

**No NBA data are included in this repository** (reasons in [`docs/data-and-attribution.md`](../docs/data-and-attribution.md)).
`.gitignore` excludes `data/raw/` and `data/processed/`. Running the pipeline creates them:

```
data/raw/nba_stats/        unchanged API responses (2 JSON files) + acquisition_log.jsonl
data/processed/            games.csv, team_game.csv, player_game.csv, analysis_dataset.csv,
                           split_assignment.csv and the modelling intermediates
```

## Rebuild

```bash
python scripts/01_acquire_nba_stats.py   # 2 requests to the NBA Stats API via nba_api; skipped if the raw files already exist
python scripts/02_build_tables.py        # raw JSON -> games / team_game / player_game tables
```

## What a correct rebuild looks like

| Raw file (as retrieved 2026-12-19) | Rows | SHA-256 |
|---|---|---|
| `leaguegamelog_player_2025-26_regular_season.json` | 26,651 | `8557aaf00b365ad1487c001cedada2fd6d88a83941130f87065dd771af8df28f` |
| `leaguegamelog_team_2025-26_regular_season.json` | 2,460 | `10d8dc798a74863927696adfd527ffc83ece9678d85472dd950aec04ad3c665b` |

The hashes identify the files behind every number reported here. A fresh download can differ slightly if the NBA has corrected
historical box scores since; in that case compare row counts first and treat small numerical differences as expected.
