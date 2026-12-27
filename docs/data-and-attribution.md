# Data and attribution

## Source

| | |
|---|---|
| Provider | NBA Stats (`stats.nba.com`), endpoint `leaguegamelog` |
| Access | open-source Python client `nba_api` v1.11.4 (S. Patel, <https://github.com/swar/nba_api>) |
| Scope | 2025-26 regular season: team log (2,460 rows) and player log (26,651 rows) |
| Retrieved | 2026-12-19, two requests (about five seconds apart) |
| Result | 30 teams, 1,230 games, 2,460 team-game rows, 26,651 player-game rows |

`stats.nba.com` is an **unofficial, undocumented** API (as the `nba_api` documentation notes); its structure and availability can change
without notice. The pipeline stores the responses unchanged and writes an `acquisition_log.jsonl` (request time, endpoint, row count).

## What is, and is not, in this repository

**Included:** analysis code, aggregated result tables, figures, documentation, and the SHA-256 hashes of the raw files
([`data/README.md`](../data/README.md)).

**Not included, and why:**

- **Raw API responses and processed tables** (team-game and player-game rows). Redistribution terms for NBA data are not settled for this
  project: the data are subject to NBA.com's terms of use, which were not reviewed in detail here, and the player-game rows identify
  individual players. Anyone can rebuild them locally with steps 01-02 and is responsible for complying with those terms.
- **Basketball-Reference data.** Used once, for a season-average cross-check (below); not redistributed.

## Cross-checks done during the original project

- **Automated quality checks** (`results/data_quality_report.md`): 30 PASS, 0 FAIL, 14 INFO. Examples: team totals equal the sum of player
  rows; `PTS = 2·FGM + 3PM + FTM` on every row; undefined shooting percentages occur exactly when the attempts are zero.
- **Box-score sample** (`results/boxscore_sample_check.md`): three games compared with the box-score endpoint. Points are equal for every
  matched player; players that appear only in the box score are did-not-play / inactive entries, which the game log does not carry.
- **Season-average cross-check** against Basketball-Reference's per-game table: 645 player-team pairs matched, 17 appear only there and
  16 only in the NBA Stats log (reported in the original project; the comparison data and script are not part of this repository).

## Known limitations of the source

- `leaguegamelog` has no did-not-play rows, and player minutes are integer-rounded.
- Five games have no identifiable home team; they form the category "Undetermined" (10 team-game rows).
- Positions, starters and conference are not in the base tables.
- The NBA may correct historical box scores, so a fresh download can differ slightly from the one used here.

## Software

`nba_api` 1.11.4, pandas, NumPy, SciPy, statsmodels, scikit-learn, matplotlib. Exact versions are pinned in [`requirements.txt`](../requirements.txt).

## Disclaimer

This is an independent analysis. It is not affiliated with, endorsed by, or sponsored by the NBA or any team.
