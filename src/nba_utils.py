"""Reusable functions for the NBA week-1 analysis.

Infrastructure (loading, cleaning, reshaping, merging) is implemented and
tested, so session time goes to the analysis itself. The three analysis
functions are yours to implement in VS Code with your coding agent, then
import from notebooks/nba_analysis.ipynb.

Dataset: Kaggle "NBA Games" (games.csv + games_details.csv), seasons
2004-2022. In games.csv, SEASON is the year the season started
(e.g. 2021 = the 2021-22 season) and each row is one game.
games_details.csv is one row per player per game and has no win column.
"""
import pandas as pd
import math
from scipy.stats import binomtest, ttest_ind

GAMES_COLUMNS = [
    "GAME_DATE_EST", "GAME_ID", "HOME_TEAM_ID", "VISITOR_TEAM_ID",
    "SEASON", "PTS_home", "PTS_away", "HOME_TEAM_WINS",
]
DETAILS_COLUMNS = ["GAME_ID", "TEAM_ID", "FGA", "FG3A", "FTA", "TO"]


# --------------------------------------------------------------------------
# Infrastructure: implemented. Read it, run it, be ready to explain it.
# --------------------------------------------------------------------------

def load_games(path: str) -> pd.DataFrame:
    """Load games.csv, parse dates, and fail loudly if columns are missing."""
    df = pd.read_csv(path, parse_dates=["GAME_DATE_EST"])
    missing = [c for c in GAMES_COLUMNS if c not in df.columns]
    if missing:
        raise ValueError(f"games.csv is missing expected columns: {missing}")
    return df


def clean_games(df: pd.DataFrame) -> pd.DataFrame:
    """Drop duplicate game IDs and incomplete games; print what was removed."""
    before = len(df)
    out = (
        df.drop_duplicates(subset="GAME_ID")
          .dropna(subset=["HOME_TEAM_WINS", "PTS_home", "PTS_away"])
          .sort_values("GAME_DATE_EST")
          .reset_index(drop=True)
    )
    print(f"clean_games: {before} -> {len(out)} rows ({before - len(out)} removed)")
    return out


def regular_season_games(df: pd.DataFrame) -> pd.DataFrame:
    """Regular-season games only, across all seasons.

    GAME_ID's first digit encodes the game type (1 = preseason,
    2 = regular season, 4 = playoffs) -- the contamination found in the
    2026-12-28 sanity check. Q1 must use this too: home advantage computed
    on the raw file would mix preseason and playoff games into every
    season, not just into Q2/Q3.
    """
    return df[df["GAME_ID"] // 10_000_000 == 2].reset_index(drop=True)


def to_team_games(df: pd.DataFrame, season: int = 2021,
                  regular_season_only: bool = True) -> pd.DataFrame:
    """One row per team per game (long format) for a single season.

    games.csv is one row per game, which cannot answer per-team questions.
    This stacks the home and away sides so each team has its own row with
    its own win flag. Default season 2021 = 2021-22, the last full season
    in the file.

    The file also contains preseason and playoff games (found 2026-12-28:
    86-110 games per team in 2021-22 instead of 82). GAME_ID's first digit
    encodes the type: 1 = preseason, 2 = regular season, 4 = playoffs.
    Regular season only is the default, so each team has exactly 82 games.
    """
    season_df = df[df["SEASON"] == season]
    if regular_season_only:
        season_df = regular_season_games(season_df)
    if season_df.empty:
        raise ValueError(f"No games for SEASON={season}. Available: "
                         f"{sorted(df['SEASON'].dropna().unique())}")
    home = pd.DataFrame({
        "GAME_ID": season_df["GAME_ID"],
        "GAME_DATE_EST": season_df["GAME_DATE_EST"],
        "TEAM_ID": season_df["HOME_TEAM_ID"],
        "OPPONENT_ID": season_df["VISITOR_TEAM_ID"],
        "IS_HOME": 1,
        "WIN": season_df["HOME_TEAM_WINS"].astype(int),
        "PTS_FOR": season_df["PTS_home"],
        "PTS_AGAINST": season_df["PTS_away"],
    })
    away = pd.DataFrame({
        "GAME_ID": season_df["GAME_ID"],
        "GAME_DATE_EST": season_df["GAME_DATE_EST"],
        "TEAM_ID": season_df["VISITOR_TEAM_ID"],
        "OPPONENT_ID": season_df["HOME_TEAM_ID"],
        "IS_HOME": 0,
        "WIN": 1 - season_df["HOME_TEAM_WINS"].astype(int),
        "PTS_FOR": season_df["PTS_away"],
        "PTS_AGAINST": season_df["PTS_home"],
    })
    return (
        pd.concat([home, away], ignore_index=True)
          .sort_values(["TEAM_ID", "GAME_DATE_EST"])
          .reset_index(drop=True)
    )


def build_team_game_details(games: pd.DataFrame,
                            details: pd.DataFrame,
                            season: int = 2021) -> pd.DataFrame:
    """Team-level shooting per game, with the win flag attached (for Q3).

    games_details.csv is player-level with no win column, so: aggregate to
    GAME_ID + TEAM_ID, then merge with the long-format games to get WIN.
    Adds FG3_RATE (3PA/FGA, pace-free) and PACE_PROXY (possessions estimate).
    """
    missing = [c for c in DETAILS_COLUMNS if c not in details.columns]
    if missing:
        raise ValueError(f"games_details.csv is missing columns: {missing}")
    team_shots = (
        details.groupby(["GAME_ID", "TEAM_ID"], as_index=False)[["FGA", "FG3A", "FTA", "TO"]]
               .sum()
    )
    team_games = to_team_games(games, season=season)
    merged = team_games.merge(
        team_shots, on=["GAME_ID", "TEAM_ID"], how="inner"
    )
    # An inner merge silently drops team-games with no player rows in
    # games_details.csv. Report coverage so a short merge is a finding,
    # not a hidden bias in Q3 (expect 2,460 rows for 2021-22).
    print(f"build_team_game_details: {len(merged)} of {len(team_games)} "
          f"team-games matched ({len(team_games) - len(merged)} dropped)")
    merged["FG3_RATE"] = merged["FG3A"] / merged["FGA"]
    merged["PACE_PROXY"] = merged["FGA"] + 0.44 * merged["FTA"] + merged["TO"]
    return merged


# --------------------------------------------------------------------------
# Analysis: yours to implement. Predict each result BEFORE running it.
# --------------------------------------------------------------------------

def home_advantage(df: pd.DataFrame) -> dict:
    """Q1: Home win rate vs 50%: binomial test (p-value) + effect size."""
    reg_df = regular_season_games(df)
    n_games = len(reg_df)
    home_wins = int(reg_df["HOME_TEAM_WINS"].sum())
    home_win_rate = home_wins / n_games

    # השערת האפס: p=0.5 (אין יתרון ביתיות, סיכוי של 50/50)
    test = binomtest(k=home_wins, n=n_games, p=0.5)
    p_value = test.pvalue

    # גודל האפקט: Cohen's h
    cohens_h = 2 * math.asin(math.sqrt(home_win_rate)) - 2 * math.asin(math.sqrt(0.5))

    return {
        "n_games": n_games,
        "home_win_rate": round(home_win_rate, 4),
        "p_value": p_value,
        "cohens_h": round(cohens_h, 4),
    }

NBA_TEAMS = {
    1610612737: "Atlanta Hawks",
    1610612738: "Boston Celtics",
    1610612739: "Cleveland Cavaliers",
    1610612740: "New Orleans Pelicans",
    1610612741: "Chicago Bulls",
    1610612742: "Dallas Mavericks",
    1610612743: "Denver Nuggets",
    1610612744: "Golden State Warriors",
    1610612745: "Houston Rockets",
    1610612746: "LA Clippers",
    1610612747: "Los Angeles Lakers",
    1610612748: "Miami Heat",
    1610612749: "Milwaukee Bucks",
    1610612750: "Minnesota Timberwolves",
    1610612751: "Brooklyn Nets",
    1610612752: "New York Knicks",
    1610612753: "Orlando Magic",
    1610612754: "Indiana Pacers",
    1610612755: "Philadelphia 76ers",
    1610612756: "Phoenix Suns",
    1610612757: "Portland Trail Blazers",
    1610612758: "Sacramento Kings",
    1610612759: "San Antonio Spurs",
    1610612760: "Oklahoma City Thunder",
    1610612761: "Toronto Raptors",
    1610612762: "Utah Jazz",
    1610612763: "Memphis Grizzlies",
    1610612764: "Washington Wizards",
    1610612765: "Detroit Pistons",
    1610612766: "Charlotte Hornets",
}


def second_half_improvement(df: pd.DataFrame, season: int = 2021,
                            min_games_per_half: int = 15) -> pd.DataFrame:
    """Q2: Per team, win% in half 2 minus win% in half 1 (2021-22 only)."""
    team_games = to_team_games(df, season=season)

    # מספור המשחקים לכל קבוצה לפי תאריך (0..81) וחלוקה לשני חצאים
    team_games["GAME_NUM"] = team_games.groupby("TEAM_ID").cumcount()
    team_games["HALF"] = team_games["GAME_NUM"].apply(lambda x: 1 if x < 41 else 2)

    # חישוב אחוז ניצחונות ומספר משחקים לכל קבוצה בכל חצי
    summary = (
        team_games.groupby(["TEAM_ID", "HALF"])["WIN"]
                  .agg(["mean", "count"])
                  .unstack("HALF")
    )

    # סינון לפי מינימום משחקים בכל חצי
    valid = (summary["count"][1] >= min_games_per_half) & (summary["count"][2] >= min_games_per_half)
    summary = summary[valid]

    # בניית טבלת תוצאות נקייה עם שם קבוצה
    result = pd.DataFrame({
        "TEAM_ID": summary.index,
        "TEAM_NAME": summary.index.map(NBA_TEAMS),
        "HALF1_WIN_PCT": summary["mean"][1].round(4),
        "HALF2_WIN_PCT": summary["mean"][2].round(4),
        "HALF1_GAMES": summary["count"][1].astype(int),
        "HALF2_GAMES": summary["count"][2].astype(int),
    }).reset_index(drop=True)

    result["IMPROVEMENT"] = (result["HALF2_WIN_PCT"] - result["HALF1_WIN_PCT"]).round(4)

    return result.sort_values("IMPROVEMENT", ascending=False).reset_index(drop=True)


def three_point_analysis(games: pd.DataFrame, details: pd.DataFrame,
                         season: int = 2021) -> dict:
    """Q3: Do teams that shoot more threes win more -- controlling for pace?"""
    merged = build_team_game_details(games, details, season=season)

    # חלוקה לניצחונות מול הפסדים לפי FG3_RATE (מנוטרל קצב משחק)
    wins = merged[merged["WIN"] == 1]["FG3_RATE"].dropna()
    losses = merged[merged["WIN"] == 0]["FG3_RATE"].dropna()

    mean_win = wins.mean()
    mean_loss = losses.mean()
    diff = mean_win - mean_loss

    # מבחן t לשני מדגמים בלתי תלויים (Welch's t-test)
    t_stat, p_value = ttest_ind(wins, losses, equal_var=False)

    # גודל אפקט: Cohen's d
    pooled_std = math.sqrt((wins.var(ddof=1) + losses.var(ddof=1)) / 2)
    cohens_d = diff / pooled_std

    # קורלציה פשוטה בין FG3_RATE ל-WIN
    corr = merged["FG3_RATE"].corr(merged["WIN"])

    return {
        "n_team_games": len(merged),
        "fg3_rate_wins": round(mean_win, 4),
        "fg3_rate_losses": round(mean_loss, 4),
        "diff": round(diff, 4),
        "p_value": round(p_value, 6),
        "cohens_d": round(cohens_d, 4),
        "correlation": round(corr, 4),
    }
