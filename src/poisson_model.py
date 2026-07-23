"""
Poisson baseline model.

Classic approach (Maher 1982 / basis for Dixon-Coles): assume home and
away goals are independent Poisson-distributed, with each team having an
"attack strength" (goals it tends to score, relative to league average)
and "defense strength" (goals it tends to concede, relative to league
average). Multiply attack x defense x league-average-goals to get each
team's expected goals (lambda) for a given match, then read off P(home
win) / P(draw) / P(away win) from the Poisson distribution.

Train/test split: fit ratings on all seasons before the test season
(originally 5 seasons, now the full history back to 2000-01 -- see
expand_data.py). Test on the just-finished 2025-26 season, which the
model never saw. This is a genuine out-of-sample test, not just a
held-out random sample -- exactly what you want to know before trusting
predictions for 2026-27.
"""

import numpy as np
import pandas as pd
from scipy.stats import poisson
from pathlib import Path

from features import build_team_match_log
from odds_benchmark import brier_score_multiclass, log_loss_multiclass

DATA_DIR = Path(__file__).resolve().parent.parent / "data" / "processed"
TRAIN_CUTOFF = "2025-08-01"  # everything before this = train, on/after = test
MAX_GOALS = 10               # truncate the Poisson goal grid at 10 -- P(11+) is negligible


def fit_ratings(train_log: pd.DataFrame) -> dict:
    """
    Returns a dict of team -> {attack, defense}, plus league-average
    home/away goals, all computed from training data only.
    """
    league_avg_home = train_log.loc[train_log["IsHome"], "GoalsFor"].mean()
    league_avg_away = train_log.loc[~train_log["IsHome"], "GoalsFor"].mean()

    ratings = {}
    for team, grp in train_log.groupby("Team"):
        home_rows = grp[grp["IsHome"]]
        away_rows = grp[~grp["IsHome"]]

        home_scored_ratio = (home_rows["GoalsFor"].mean() / league_avg_home
                              if len(home_rows) else 1.0)
        away_scored_ratio = (away_rows["GoalsFor"].mean() / league_avg_away
                              if len(away_rows) else 1.0)

        home_conceded_ratio = (home_rows["GoalsAgainst"].mean() / league_avg_away
                                if len(home_rows) else 1.0)
        away_conceded_ratio = (away_rows["GoalsAgainst"].mean() / league_avg_home
                                if len(away_rows) else 1.0)

        ratings[team] = {
            "attack_home": home_scored_ratio,
            "attack_away": away_scored_ratio,
            "defense_home": home_conceded_ratio,
            "defense_away": away_conceded_ratio,
        }

    return {
        "ratings": ratings,
        "league_avg_home": league_avg_home,
        "league_avg_away": league_avg_away,
    }


def get_rating(model: dict, team: str, key: str, default: float = 1.0) -> float:
    """Unseen team (promoted, or not enough history) -> neutral rating of 1.0."""
    return model["ratings"].get(team, {}).get(key, default)


def predict_lambdas(model: dict, home_team: str, away_team: str) -> tuple:
    home_attack = get_rating(model, home_team, "attack_home")
    away_defense = get_rating(model, away_team, "defense_away")
    away_attack = get_rating(model, away_team, "attack_away")
    home_defense = get_rating(model, home_team, "defense_home")

    lambda_home = model["league_avg_home"] * home_attack * away_defense
    lambda_away = model["league_avg_away"] * away_attack * home_defense

    return lambda_home, lambda_away


def outcome_probs_from_lambdas(lambda_home: float, lambda_away: float) -> tuple:
    """
    Independence assumption: Dixon-Coles adds a small correction for
    low-scoring games (0-0, 1-0, 0-1, 1-1 are slightly more correlated in
    reality) but this is a reasonable and honest baseline without it.
    """
    goals = np.arange(0, MAX_GOALS + 1)
    p_home = poisson.pmf(goals, lambda_home)
    p_away = poisson.pmf(goals, lambda_away)
    grid = np.outer(p_home, p_away)

    p_home_win = np.tril(grid, -1).sum()
    p_draw = np.trace(grid)
    p_away_win = np.triu(grid, 1).sum()

    total = p_home_win + p_draw + p_away_win
    return p_home_win / total, p_draw / total, p_away_win / total


def main():
    matches = pd.read_csv(DATA_DIR / "matches_full.csv")
    matches["Date"] = pd.to_datetime(matches["Date"])

    train_matches = matches[matches["Date"] < TRAIN_CUTOFF]
    test_matches = matches[matches["Date"] >= TRAIN_CUTOFF].copy()

    print(f"Train: {len(train_matches)} matches "
          f"(seasons {train_matches['Season'].min()} to {train_matches['Season'].max()})")
    print(f"Test:  {len(test_matches)} matches (2025-26 season, fully held out)\n")

    train_log = build_team_match_log(train_matches)
    model = fit_ratings(train_log)

    print("Sample fitted ratings (top attack_home, 1.0 = league average):")
    ratings_df = pd.DataFrame(model["ratings"]).T.sort_values("attack_home", ascending=False)
    print(ratings_df.head(5).round(3))
    print()

    preds = test_matches.apply(
        lambda row: predict_lambdas(model, row["HomeTeam"], row["AwayTeam"]),
        axis=1, result_type="expand"
    )
    test_matches["lambda_home"], test_matches["lambda_away"] = preds[0], preds[1]

    probs = test_matches.apply(
        lambda row: outcome_probs_from_lambdas(row["lambda_home"], row["lambda_away"]),
        axis=1, result_type="expand"
    )
    test_matches["poisson_prob_home"] = probs[0]
    test_matches["poisson_prob_draw"] = probs[1]
    test_matches["poisson_prob_away"] = probs[2]

    actual_idx = np.select(
        [test_matches["FTHG"] > test_matches["FTAG"], test_matches["FTHG"] == test_matches["FTAG"]],
        [0, 1], default=2
    )
    model_probs = test_matches[["poisson_prob_home", "poisson_prob_draw", "poisson_prob_away"]].values

    brier = brier_score_multiclass(model_probs, actual_idx)
    logloss = log_loss_multiclass(model_probs, actual_idx)

    naive_probs_train = np.array([
        (train_matches["FTR"] == "H").mean(),
        (train_matches["FTR"] == "D").mean(),
        (train_matches["FTR"] == "A").mean(),
    ])
    naive_probs = np.tile(naive_probs_train, (len(test_matches), 1))
    naive_brier = brier_score_multiclass(naive_probs, actual_idx)
    naive_logloss = log_loss_multiclass(naive_probs, actual_idx)

    print("=" * 60)
    print("RESULTS ON HELD-OUT 2025-26 SEASON (never seen during fitting)")
    print("=" * 60)
    print(f"{'Model':<30}{'Brier':>10}{'Log loss':>12}")
    print(f"{'Naive (train freq baseline)':<30}{naive_brier:>10.4f}{naive_logloss:>12.4f}")
    print(f"{'Poisson (attack/defense)':<30}{brier:>10.4f}{logloss:>12.4f}")
    print(f"\nMarket benchmark (from earlier, different seasons): Brier 0.5672, Log loss 0.9572")
    improvement = (naive_brier - brier) / naive_brier * 100
    print(f"\nPoisson model improves on naive baseline by {improvement:.1f}% (Brier score)")

    test_matches.to_csv(DATA_DIR / "poisson_predictions.csv", index=False)
    print(f"\nSaved predictions to poisson_predictions.csv")


if __name__ == "__main__":
    main()
