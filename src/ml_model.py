"""
ML layer: gradient boosting (XGBoost) on top of the engineered features
(rolling form, Elo, rest days). Same train/test split as the Poisson
model -- fit on all seasons back to 2000-01, test on the fully held-out 2025-26
season -- so results are directly comparable across models.

Why gradient boosting over the Poisson model: it can pick up on
interactions and current-season signal (a team on a hot streak, a tired
team on short rest) that a static, whole-history attack/defense rating
can't. The tradeoff is it's a black box relative to the interpretable
Poisson ratings -- worth keeping both around, not replacing one with
the other.
"""

import numpy as np
import pandas as pd
import xgboost as xgb
from pathlib import Path

from odds_benchmark import brier_score_multiclass, log_loss_multiclass

DATA_DIR = Path(__file__).resolve().parent.parent / "data" / "processed"
TRAIN_CUTOFF = "2025-08-01"

FEATURE_COLS = [
    "home_form_points", "away_form_points",
    "home_form_goals_for", "away_form_goals_for",
    "home_form_goals_against", "away_form_goals_against",
    "home_form_shots", "away_form_shots",
    "home_form_shots_on_target", "away_form_shots_on_target",
    "home_rest_days", "away_rest_days",
    "home_elo_pre", "away_elo_pre", "elo_diff",
]


def predict_labels(probs: np.ndarray, draw_bias: float = 0.0) -> np.ndarray:
    """
    Argmax over predicted probabilities, with an optional additive bias
    toward the draw class (index 1). Plain argmax almost never picks
    draw -- draws are a genuine minority outcome (~25% base rate) and
    rarely the single highest-probability class for any given match, even
    when the model's draw probability is reasonably calibrated. draw_bias
    trades some overall accuracy for actually using the draw label; tune
    it with tune_draw_bias.py.
    """
    biased = probs.copy()
    biased[:, 1] += draw_bias
    return biased.argmax(axis=1)


def add_diff_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Explicit home-minus-away difference features. Trees can learn
    interactions on their own, but with only ~1900 training rows, giving
    the model the "relative strength" signal directly tends to help it
    converge to something sensible rather than rediscovering subtraction.
    """
    df = df.copy()
    df["form_points_diff"] = df["home_form_points"] - df["away_form_points"]
    df["form_goals_for_diff"] = df["home_form_goals_for"] - df["away_form_goals_for"]
    df["form_goals_against_diff"] = df["home_form_goals_against"] - df["away_form_goals_against"]
    df["rest_days_diff"] = df["home_rest_days"] - df["away_rest_days"]
    return df


def main():
    matches = pd.read_csv(DATA_DIR / "matches_full.csv")
    matches["Date"] = pd.to_datetime(matches["Date"])
    matches = add_diff_features(matches)

    all_feature_cols = FEATURE_COLS + [
        "form_points_diff", "form_goals_for_diff",
        "form_goals_against_diff", "rest_days_diff",
    ]

    # target: 0=home win, 1=draw, 2=away win -- same convention as the
    # Poisson model and odds benchmark, so scores are comparable
    matches["target"] = np.select(
        [matches["FTHG"] > matches["FTAG"], matches["FTHG"] == matches["FTAG"]],
        [0, 1], default=2
    )

    train = matches[matches["Date"] < TRAIN_CUTOFF].copy()
    test = matches[matches["Date"] >= TRAIN_CUTOFF].copy()

    # impute missing (first-ever-match) rows with the training median --
    # only a handful of rows, mainly newly promoted teams' first match
    # in the whole 6-season window
    medians = train[all_feature_cols].median()
    train[all_feature_cols] = train[all_feature_cols].fillna(medians)
    test[all_feature_cols] = test[all_feature_cols].fillna(medians)

    print(f"Train: {len(train)} matches | Test: {len(test)} matches")
    print(f"Features used ({len(all_feature_cols)}): {all_feature_cols}\n")

    model = xgb.XGBClassifier(
        objective="multi:softprob",
        num_class=3,
        n_estimators=200,
        max_depth=3,          # shallow trees -- ~1900 rows is not a lot of data,
                               # deep trees would overfit fast
        learning_rate=0.03,
        subsample=0.8,
        colsample_bytree=0.8,
        reg_lambda=2.0,
        eval_metric="mlogloss",
        random_state=42,
    )
    model.fit(train[all_feature_cols], train["target"])

    test_probs = model.predict_proba(test[all_feature_cols])

    brier = brier_score_multiclass(test_probs, test["target"].values)
    logloss = log_loss_multiclass(test_probs, test["target"].values)

    naive_probs_train = np.array([
        (train["target"] == 0).mean(),
        (train["target"] == 1).mean(),
        (train["target"] == 2).mean(),
    ])
    naive_probs = np.tile(naive_probs_train, (len(test), 1))
    naive_brier = brier_score_multiclass(naive_probs, test["target"].values)
    naive_logloss = log_loss_multiclass(naive_probs, test["target"].values)

    print("=" * 60)
    print("FEATURE IMPORTANCE (gain-based)")
    print("=" * 60)
    importance = pd.Series(
        model.feature_importances_, index=all_feature_cols
    ).sort_values(ascending=False)
    print(importance.round(3).to_string())

    print("\n" + "=" * 60)
    print("RESULTS ON HELD-OUT 2025-26 SEASON")
    print("=" * 60)
    print(f"{'Model':<32}{'Brier':>10}{'Log loss':>12}")
    print(f"{'Naive (train freq baseline)':<32}{naive_brier:>10.4f}{naive_logloss:>12.4f}")
    print(f"{'Poisson (attack/defense)':<32}{0.6348:>10.4f}{1.0528:>12.4f}")
    print(f"{'XGBoost (form+Elo+rest)':<32}{brier:>10.4f}{logloss:>12.4f}")
    print(f"{'Market benchmark (other seasons)':<32}{0.5715:>10.4f}{0.9627:>12.4f}")

    test["xgb_prob_home"] = test_probs[:, 0]
    test["xgb_prob_draw"] = test_probs[:, 1]
    test["xgb_prob_away"] = test_probs[:, 2]
    test.to_csv(DATA_DIR / "xgb_predictions.csv", index=False)
    print(f"\nSaved predictions to xgb_predictions.csv")


if __name__ == "__main__":
    main()
