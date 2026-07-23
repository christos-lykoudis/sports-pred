"""
Tune the draw_bias constant used to turn predict_fixtures.py's argmax
into something that actually predicts a draw sometimes.

Plain argmax over the XGBoost model's probabilities almost never selects
draw -- it's a true minority class (~25% base rate) and rarely the single
highest-probability outcome, even in matches the model considers close.
Adding a constant to prob_draw before taking argmax (see
ml_model.predict_labels) lets you trade some overall accuracy for
recovering draw predictions. This script sweeps that constant across the
same expanding-window CV folds as cv_evaluation.py and reports accuracy
and per-class recall so you can pick a value with an informed sense of
the tradeoff.
"""

import numpy as np
import pandas as pd
import xgboost as xgb
from pathlib import Path

from ml_model import add_diff_features, FEATURE_COLS, predict_labels
from cv_evaluation import SEASONS_ORDERED

DATA_DIR = Path(__file__).resolve().parent.parent / "data" / "processed"

BIAS_SWEEP = [0.00, 0.02, 0.04, 0.06, 0.08, 0.10, 0.12, 0.15, 0.20]


def run_fold_probs(train: pd.DataFrame, test: pd.DataFrame, all_cols: list) -> tuple:
    medians = train[all_cols].median()
    train_x = train[all_cols].fillna(medians)
    test_x = test[all_cols].fillna(medians)

    train_y = np.select(
        [train["FTHG"] > train["FTAG"], train["FTHG"] == train["FTAG"]], [0, 1], default=2
    )
    actual = np.select(
        [test["FTHG"] > test["FTAG"], test["FTHG"] == test["FTAG"]], [0, 1], default=2
    )

    model = xgb.XGBClassifier(
        objective="multi:softprob", num_class=3, n_estimators=200, max_depth=3,
        learning_rate=0.03, subsample=0.8, colsample_bytree=0.8, reg_lambda=2.0,
        eval_metric="mlogloss", random_state=42,
    )
    model.fit(train_x, train_y)
    return model.predict_proba(test_x), actual


def main():
    matches = pd.read_csv(DATA_DIR / "matches_full.csv")
    matches["Date"] = pd.to_datetime(matches["Date"])
    matches = add_diff_features(matches)
    all_feature_cols = FEATURE_COLS + [
        "form_points_diff", "form_goals_for_diff", "form_goals_against_diff", "rest_days_diff",
    ]

    test_seasons = SEASONS_ORDERED[-5:]

    all_probs, all_actual = [], []
    for test_season in test_seasons:
        i = SEASONS_ORDERED.index(test_season)
        train_seasons = SEASONS_ORDERED[:i]
        train = matches[matches["Season"].isin(train_seasons)]
        test = matches[matches["Season"] == test_season]

        probs, actual = run_fold_probs(train, test, all_feature_cols)
        all_probs.append(probs)
        all_actual.append(actual)
        print(f"Fold done: test={test_season} (n={len(test)})")

    probs = np.concatenate(all_probs)
    actual = np.concatenate(all_actual)
    n_draws_actual = (actual == 1).sum()

    print("\n" + "=" * 78)
    print(f"DRAW BIAS SWEEP (pooled across {len(test_seasons)} held-out seasons, "
          f"n={len(actual)}, actual draws={n_draws_actual} [{n_draws_actual/len(actual)*100:.1f}%])")
    print("=" * 78)
    print(f"{'bias':>6} {'accuracy':>9} {'draws predicted':>16} "
          f"{'home recall':>12} {'draw recall':>12} {'away recall':>12}")

    rows = []
    for bias in BIAS_SWEEP:
        labels = predict_labels(probs, draw_bias=bias)
        accuracy = (labels == actual).mean()
        n_draws_pred = (labels == 1).sum()

        recalls = {}
        for cls in (0, 1, 2):
            mask = actual == cls
            recalls[cls] = (labels[mask] == cls).mean() if mask.any() else float("nan")

        rows.append({
            "bias": bias, "accuracy": accuracy, "draws_predicted": n_draws_pred,
            "home_recall": recalls[0], "draw_recall": recalls[1], "away_recall": recalls[2],
        })
        print(f"{bias:>6.2f} {accuracy*100:>8.1f}% {n_draws_pred:>16d} "
              f"{recalls[0]*100:>11.1f}% {recalls[1]*100:>11.1f}% {recalls[2]*100:>11.1f}%")

    pd.DataFrame(rows).to_csv(DATA_DIR / "draw_bias_sweep.csv", index=False)
    print(f"\nSaved sweep results to draw_bias_sweep.csv")
    print("\nPick the smallest bias that gives you a draw recall you're happy")
    print("with -- accuracy monotonically degrades as bias increases past 0,")
    print("since draws are genuinely the hardest outcome to call.")


if __name__ == "__main__":
    main()
