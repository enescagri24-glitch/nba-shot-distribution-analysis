# Boxscore sample cross-check (scripts/04_boxscore_sample_check.py)

## Game 0022500001
- boxscore players: 27; leaguegamelog players: 20
- in boxscore but not in leaguegamelog: 7 (comments: {"DNP - Coach's Decision": 5, 'DND - Injury/Illness': 2})
- in leaguegamelog but not in boxscore: 0
- points equal for matched players: True (n=20)
- starters flagged (position != ''): 10

## Game 0022500005
- boxscore players: 25; leaguegamelog players: 23
- in boxscore but not in leaguegamelog: 2 (comments: {"DNP - Coach's Decision": 2})
- in leaguegamelog but not in boxscore: 0
- points equal for matched players: True (n=23)
- starters flagged (position != ''): 10

## Game 0022500147
- boxscore players: 26; leaguegamelog players: 20
- in boxscore but not in leaguegamelog: 6 (comments: {"DNP - Coach's Decision": 6})
- in leaguegamelog but not in boxscore: 0
- points equal for matched players: True (n=20)
- starters flagged (position != ''): 10

_Three lines that quoted raw box-score minutes strings were removed for the public release: raw NBA values are not redistributed in this repository._
