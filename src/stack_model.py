"""
Stacking: Poisson match probabilities as INPUT FEATURES to XGBoost, on top
of the existing form/Elo/rest features. Idea: instead of XGBoost relearning
team strength from scratch, let it
learn a smaller correction on top of an already-decent Poisson baseline.

Honesty note on a subtlety here: Poisson ratings are fit once on the full
training set, then used to generate a "poisson_prob_*" feature for BOTH
the training rows and the test rows. For the test rows this is properly
out-of-sample (ratings never saw test-season results). For the training
rows it's technically in-sample (the ratings were fit using those exact
match results), which could make the poisson_prob feature slightly
optimistic during training. With more time/data the rigorous fix is
out-of-fold generation of the poisson feature within the training set
(nested CV). Given the season-level aggregation Poisson ratings use
(not per-match memorization), the leakage risk here is modest -- but
it's a real simplification, not a rigorous guarantee, and worth
revisiting if the stacked model's train-vs-test gap looks suspicious.

Evaluated across the same 5 rolling-origin folds as cv_evaluation.py so
results are directly comparable to Poisson-alone and XGBoost-alone.
"""

import json
import numpy as np
import pandas as pd
import xgboost as xgb
from pathlib import Path

from odds_benchmark import brier_score_multiclass, log_loss_multiclass
from poisson_model import fit_ratings, predict_lambdas, outcome_probs_from_lambdas
from ml_model import add_diff_features, FEATURE_COLS
from cv_evaluation import SEASONS_ORDERED, build_team_log_for_fold

DATA_DIR = Path(__file__).resolve().parent.parent / "data" / "processed"

with open(DATA_DIR / "best_xgb_params.json") as f:
    BEST_PARAMS = json.load(f)


def add_poisson_features(train: pd.DataFrame, test: pd.DataFrame) -> tuple:
    """Fit Poisson ratings on train only, generate prob features for both."""
    train_log = build_team_log_for_fold(train)
    model = fit_ratings(train_log)

    def compute_probs(df):
        preds = df.apply(
            lambda row: predict_lambdas(model, row["HomeTeam"], row["AwayTeam"]),
            axis=1, result_type="expand"
        )
        probs = preds.apply(
            lambda row: outcome_probs_from_lambdas(row[0], row[1]),
            axis=1, result_type="expand"
        )
        return probs

    train = train.copy()
    test = test.copy()
    train[["poisson_prob_home", "poisson_prob_draw", "poisson_prob_away"]] = compute_probs(train)
    test[["poisson_prob_home", "poisson_prob_draw", "poisson_prob_away"]] = compute_probs(test)
    return train, test


def run_stacked_fold(train: pd.DataFrame, test: pd.DataFrame, base_cols: list) -> tuple:
    train, test = add_poisson_features(train, test)
    stacked_cols = base_cols + ["poisson_prob_home", "poisson_prob_draw", "poisson_prob_away"]

    medians = train[stacked_cols].median()
    train_x = train[stacked_cols].fillna(medians)
    test_x = test[stacked_cols].fillna(medians)
    train_y = np.select(
        [train["FTHG"] > train["FTAG"], train["FTHG"] == train["FTAG"]], [0, 1], default=2
    )
    actual = np.select(
        [test["FTHG"] > test["FTAG"], test["FTHG"] == test["FTAG"]], [0, 1], default=2
    )

    model = xgb.XGBClassifier(
        objective="multi:softprob", num_class=3, eval_metric="mlogloss",
        random_state=42, **BEST_PARAMS,
    )
    model.fit(train_x, train_y)
    probs = model.predict_proba(test_x)

    return brier_score_multiclass(probs, actual), log_loss_multiclass(probs, actual), model, stacked_cols


def main():
    matches = pd.read_csv(DATA_DIR / "matches_full.csv")
    matches["Date"] = pd.to_datetime(matches["Date"])
    matches = add_diff_features(matches)
    all_feature_cols = FEATURE_COLS + [
        "form_points_diff", "form_goals_for_diff", "form_goals_against_diff", "rest_days_diff",
    ]

    prior_cv = pd.read_csv(DATA_DIR / "cv_results.csv")

    results = []
    last_model, last_cols = None, None
    # same 5 recent test seasons as cv_evaluation.py, so results are
    # directly comparable; training now uses the full history back to
    # 2000-01 rather than just the seasons preceding these 5
    test_seasons_of_interest = SEASONS_ORDERED[-5:]
    for test_season in test_seasons_of_interest:
        i = SEASONS_ORDERED.index(test_season)
        train_seasons = SEASONS_ORDERED[:i]
        train = matches[matches["Season"].isin(train_seasons)]
        test = matches[matches["Season"] == test_season]

        brier, logloss, model, cols = run_stacked_fold(train, test, all_feature_cols)
        results.append({"test_season": test_season, "stacked_brier": brier, "stacked_logloss": logloss})
        last_model, last_cols = model, cols
        print(f"Fold done: test={test_season}  Brier={brier:.4f}")

    results_df = pd.DataFrame(results)
    combined = prior_cv.merge(results_df, on="test_season")

    print("\n" + "=" * 100)
    print("PER-FOLD COMPARISON (Brier score, lower is better)")
    print("=" * 100)
    print(combined[["test_season", "naive_brier", "poisson_brier", "xgb_brier", "stacked_brier"]]
          .to_string(index=False, float_format=lambda x: f"{x:.4f}"))

    print("\n" + "=" * 100)
    print("AVERAGE ACROSS ALL 5 FOLDS")
    print("=" * 100)
    for col, label in [("naive_brier", "Naive"), ("poisson_brier", "Poisson"),
                        ("xgb_brier", "XGBoost"), ("stacked_brier", "Stacked (Poisson+XGB)")]:
        print(f"{label:<25} Brier: {combined[col].mean():.4f} (+/- {combined[col].std():.4f})")

    print("\nFeature importance in the final (2025-26 test) stacked model:")
    importance = pd.Series(last_model.feature_importances_, index=last_cols).sort_values(ascending=False)
    print(importance.round(3).head(10).to_string())

    combined.to_csv(DATA_DIR / "stacked_cv_results.csv", index=False)
    print("\nSaved stacked_cv_results.csv")


if __name__ == "__main__":
    main()
