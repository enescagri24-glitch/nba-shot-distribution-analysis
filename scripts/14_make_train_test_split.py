"""Step 14 (Part 4) - Game-ID based train/test split of the model-eligible team-games.

AI-assisted code (Claude Code, Anthropic), written under the author's direction - see the repository README (AI use and contributions).

Input : data/processed/analysis_dataset.csv  (only game_id, team_id, team_abbr, model_eligible are used)
Output: data/processed/split_assignment.csv  (one row per model-eligible team-game: game_id [string], team_id, team_abbr, split)
        tables/split_checks.csv              (verification of the split)

Design: whole games (both team rows together) are assigned at random, seed 411, ~80 % train / ~20 % test.
This file is THE split for all later modelling stages. The test set must not be used for method selection,
imputation comparison or hyper-parameter tuning; no outcome or predictor values are read here.
"""
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
SEED = 411
TRAIN_FRACTION = 0.80

analysis = pd.read_csv(ROOT / "data/processed/analysis_dataset.csv", dtype={"game_id": str})
eligible = analysis[analysis.model_eligible == 1][["game_id", "team_id", "team_abbr"]].copy()

game_ids = np.array(sorted(eligible.game_id.unique()))            # sorted strings -> reproducible base order
rng = np.random.RandomState(SEED)
shuffled = game_ids[rng.permutation(len(game_ids))]
n_train_games = int(round(TRAIN_FRACTION * len(game_ids)))
train_games = set(shuffled[:n_train_games])
eligible["split"] = np.where(eligible.game_id.isin(train_games), "train", "test")
eligible = eligible.sort_values(["game_id", "team_id"]).reset_index(drop=True)
eligible.to_csv(ROOT / "data/processed/split_assignment.csv", index=False)

# ------------------------------------------------------------------ verification
saved = pd.read_csv(ROOT / "data/processed/split_assignment.csv", dtype={"game_id": str})
checks = []


def record(name, ok, detail):
    checks.append({"check": name, "status": "PASS" if ok else "FAIL", "detail": detail})


tr, te = saved[saved.split == "train"], saved[saved.split == "test"]
record("all 2428 eligible team-games assigned exactly once", len(saved) == 2428 and not saved.duplicated(["game_id", "team_id"]).any()
       and set(saved.split) == {"train", "test"}, f"rows {len(saved)}")
record("train/test game_id intersection = 0", len(set(tr.game_id) & set(te.game_id)) == 0, f"intersection {len(set(tr.game_id) & set(te.game_id))}")
per_game = saved.groupby("game_id").agg(n=("team_id", "size"), n_split=("split", "nunique"))
record("both team rows of every game are in the same split", bool((per_game.n == 2).all() and (per_game.n_split == 1).all()),
       f"games with 2 rows: {(per_game.n == 2).sum()}, games split across sets: {(per_game.n_split != 1).sum()}")
record("game_id kept as 10-character strings with leading zeros", bool(saved.game_id.str.len().eq(10).all() and saved.game_id.str.startswith("002").all()),
       f"example {saved.game_id.iloc[0]}")
record("eligible rows in split file = eligible rows in analysis dataset (same keys)",
       set(zip(saved.game_id, saved.team_id)) == set(zip(eligible.game_id, eligible.team_id)), "")
record("counts (team-games)", True, f"train {len(tr)} ({100 * len(tr) / len(saved):.1f}%), test {len(te)} ({100 * len(te) / len(saved):.1f}%)")
record("counts (games)", True, f"train {tr.game_id.nunique()}, test {te.game_id.nunique()}, total {saved.game_id.nunique()}")
cover = saved.groupby(["team_abbr", "split"]).size().unstack(fill_value=0)
record("all 30 teams appear in both train and test", bool(len(cover) == 30 and (cover > 0).all().all()),
       f"team-games per team: train {cover.train.min()}-{cover.train.max()}, test {cover.test.min()}-{cover.test.max()}")
record("seed / method", True, f"numpy RandomState({SEED}).permutation of sorted game_id strings; first {n_train_games} games = train")
pd.DataFrame(checks).to_csv(ROOT / "tables/split_checks.csv", index=False)
print(pd.DataFrame(checks).to_string(max_colwidth=110))
