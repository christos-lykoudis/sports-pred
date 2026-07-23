"""
Hyperparameter tuning for the XGBoost model.

Important design choice: we do NOT tune against all 5 CV folds from
before. If we picked hyperparameters based on which ones score best
across ALL folds (including 2025-26), we'd be indirectly fitting to that
final season -- the same mistake as tuning on your test set. Instead:

  - TUNING folds: test seasons 2021-22, 2022-23, 2023-24, 2024-25 (4 folds)
    -> used to pick the best hyperparameters (by mean Brier across these).
  - FINAL HOLDOUT: test season 2025-26, completely untouched during
    tuning -> used once, at the end, to report a clean, honest estimate
    of how the tuned model performs on genuinely unseen data.

This mirrors best practice: train/tune/test as three separate roles, not
two. Training data now spans all seasons back to 2000-01 (see
expand_data.py), which gives the search much more to work with than the
original 6-season version -- but we still don't have room for a deeper
nested CV on top of that, so this two-tier split remains the minimum
needed to avoid fooling ourselves.
"""

import json
import numpy as np
import pandas as pd
import xgboost as xgb
from pathlib import Path
from itertools import product
import random

from odds_benchmark import brier_score_multiclass, log_loss_multiclass
from ml_model import add_diff_features, FEATURE_COLS
from cv_evaluation import SEASONS_ORDERED

DATA_DIR = Path(__file__).resolve().parent.parent / "data" / "processed"
random.seed(42)

TUNING_TEST_SEASONS = ["2021-22", "2022-23", "2023-24", "2024-25"]
FINAL_HOLDOUT_SEASON = "2025-26"

PARAM_GRID = {
    "max_depth": [2, 3, 4, 5, 6],
    "learning_rate": [0.01, 0.02, 0.03, 0.05, 0.1],
    "n_estimators": [100, 200, 300, 400, 500],
    "subsample": [0.7, 0.85, 1.0],
    "colsample_bytree": [0.7, 0.85, 1.0],
    "reg_lambda": [1, 2, 5, 10],
}
N_RANDOM_SAMPLES = 60


def score_params(params: dict, matches: pd.DataFrame, all_cols: list) -> tuple:
    """Average Brier/log loss for one hyperparameter set across the 4 tuning folds."""
    briers, loglosses = [], []
    for test_season in TUNING_TEST_SEASONS:
        train_seasons = SEASONS_ORDERED[:SEASONS_ORDERED.index(test_season)]
        train = matches[matches["Season"].isin(train_seasons)]
        test = matches[matches["Season"] == test_season]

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
            objective="multi:softprob", num_class=3, eval_metric="mlogloss",
            random_state=42, **params,
        )
        model.fit(train_x, train_y)
        probs = model.predict_proba(test_x)

        briers.append(brier_score_multiclass(probs, actual))
        loglosses.append(log_loss_multiclass(probs, actual))

    return np.mean(briers), np.mean(loglosses)


def main():
    matches = pd.read_csv(DATA_DIR / "matches_full.csv")
    matches["Date"] = pd.to_datetime(matches["Date"])
    matches = add_diff_features(matches)
    all_feature_cols = FEATURE_COLS + [
        "form_points_diff", "form_goals_for_diff", "form_goals_against_diff", "rest_days_diff",
    ]

    # random search over the grid
    keys = list(PARAM_GRID.keys())
    all_combos = list(product(*PARAM_GRID.values()))
    sampled = random.sample(all_combos, min(N_RANDOM_SAMPLES, len(all_combos)))

    print(f"Searching {len(sampled)} random hyperparameter combinations "
          f"(scored on tuning folds: {TUNING_TEST_SEASONS})\n")

    results = []
    for i, combo in enumerate(sampled, 1):
        params = dict(zip(keys, combo))
        mean_brier, mean_logloss = score_params(params, matches, all_feature_cols)
        results.append({**params, "mean_brier": mean_brier, "mean_logloss": mean_logloss})
        if i % 10 == 0:
            print(f"  {i}/{len(sampled)} combinations tested...")

    results_df = pd.DataFrame(results).sort_values("mean_brier")

    print("\n" + "=" * 100)
    print("TOP 5 HYPERPARAMETER COMBINATIONS (by mean Brier across tuning folds)")
    print("=" * 100)
    print(results_df.head(5).to_string(index=False, float_format=lambda x: f"{x:.4f}"))

    best_params = results_df.iloc[0][keys].to_dict()
    best_params = {k: (int(v) if k in ["max_depth", "n_estimators"] else v) for k, v in best_params.items()}

    print(f"\nBest params selected: {best_params}")
    print(f"Mean Brier on tuning folds: {results_df.iloc[0]['mean_brier']:.4f} "
          f"(untuned default was 0.6...  see earlier CV results for comparison)")

    # --- final honest check on the untouched holdout season ---
    train_seasons = SEASONS_ORDERED[:SEASONS_ORDERED.index(FINAL_HOLDOUT_SEASON)]
    train = matches[matches["Season"].isin(train_seasons)]
    test = matches[matches["Season"] == FINAL_HOLDOUT_SEASON]

    medians = train[all_feature_cols].median()
    train_x = train[all_feature_cols].fillna(medians)
    test_x = test[all_feature_cols].fillna(medians)
    train_y = np.select(
        [train["FTHG"] > train["FTAG"], train["FTHG"] == train["FTAG"]], [0, 1], default=2
    )
    actual = np.select(
        [test["FTHG"] > test["FTAG"], test["FTHG"] == test["FTAG"]], [0, 1], default=2
    )

    final_model = xgb.XGBClassifier(
        objective="multi:softprob", num_class=3, eval_metric="mlogloss",
        random_state=42, **best_params,
    )
    final_model.fit(train_x, train_y)
    final_probs = final_model.predict_proba(test_x)
    final_brier = brier_score_multiclass(final_probs, actual)
    final_logloss = log_loss_multiclass(final_probs, actual)

    print("\n" + "=" * 100)
    print(f"CLEAN HOLDOUT CHECK -- test season {FINAL_HOLDOUT_SEASON} (NEVER used during tuning)")
    print("=" * 100)
    print(f"Tuned XGBoost   Brier: {final_brier:.4f}   Log loss: {final_logloss:.4f}")
    print(f"(untuned XGBoost on this same season, from earlier: Brier 0.6374, Log loss 1.0586)")
    print(f"(Poisson on this same season, from earlier:         Brier 0.6274, Log loss 1.0424)")

    results_df.to_csv(DATA_DIR / "hyperparam_search_results.csv", index=False)
    with open(DATA_DIR / "best_xgb_params.json", "w") as f:
        json.dump(best_params, f, indent=2)
    print(f"\nSaved search results and best_xgb_params.json")


if __name__ == "__main__":
    main()
