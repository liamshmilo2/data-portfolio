# Data Portfolio

A Python data analysis project exploring home-court advantage, team improvement across the 2021–22 season, and the relationship between three-point shooting volume and winning.

## Key Findings
* **Home-court advantage is real but modest:** Across 23,244 regular-season games, home teams win **58.8%** of the time (p < 0.001, Cohen's **h = 0.18** — a small effect size). The advantage stayed above 50% every season, with a noticeable dip during the COVID-affected 2019–2021 seasons (~54–55%) before rebounding above 60% in 2022.
* **Biggest 2021–22 second-half turnaround:** The **Boston Celtics** improved the most, jumping from a **48.8%** win rate in games 1–41 to **75.6%** in games 42–82 (**+26.8 percentage points**).
* **Three-point volume alone doesn't predict wins:** Controlling for game pace using `FG3_RATE` (`3PA / FGA`), wins (**39.79%**) and losses (**40.24%**) look nearly identical (diff = -0.45%, **p = 0.12**, Cohen's d = -0.06, r = -0.03). Correlation ≠ causation here as well—shooting accuracy, roster talent, and game state (trailing teams forcing late threes) all matter.

## Data
* Source: Kaggle **NBA Games** dataset (`games.csv` and `games_details.csv`, seasons 2004–2022).
* **Regular-season games only:** Filtered using `GAME_ID` (`// 10_000_000 == 2`) to remove preseason and playoff games. Mixing them in caused teams in 2021–22 to show 86–110 games instead of 82, which would skew both the half-season split and overall home-court baseline.

## How I Used AI
* **Where it helped:** Structuring the analysis workflow, writing the three core analysis functions (`home_advantage`, `second_half_improvement`, `three_point_analysis`), formatting matplotlib charts (including pairing a boxplot with a client-friendly bar chart in Q3), and polishing English explanations.
* **What I verified myself:** Before running each analysis, I wrote my own predictions and sanity-checked the data—catching that raw data mixed preseason/playoff games (86–110 games per team instead of 82) and verifying that the final regular-season merge matched all **2,460** team-games (30 teams × 82 games) with zero rows dropped.
