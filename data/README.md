Put the Kaggle NBA Games files here (not committed to Git — see ../.gitignore):

- `games.csv` — one row per game, seasons 2004–2022.
  `SEASON=2021` is the 2021–22 season. Key columns: `GAME_DATE_EST`,
  `GAME_ID`, `HOME_TEAM_ID`, `VISITOR_TEAM_ID`, `SEASON`, `PTS_home`,
  `PTS_away`, `HOME_TEAM_WINS`.
- `games_details.csv` — one row per player per game, no win column.
  Key columns: `GAME_ID`, `TEAM_ID`, `FGA`, `FG3A`, `FTA`, `TO`.
  `build_team_game_details` in `src/nba_utils.py` aggregates it to
  team-game level and attaches the win flag.
