"""
Rolling-origin (expanding window) time-series cross-validation.

Why this matters: a single train/test split gives exactly ONE performance
number. We have no idea if that season was easy, hard, or typical for
the model. A model that looks good on one held-out season and bad on
another isn't trustworthy -- we need to see performance across several
different held-out seasons to know if the improvement over naive/baseline
is real signal or noise from a single lucky/unlucky split.

Design: expanding window, never shuffled, training on ALL history back
to 2000-01 (see expand_data.py) up to the test season:
  Fold 1: train on 2000-01..2020-21   -> test on 2021-22
  Fold 2: train on 2000-01..2021-22   -> test on 2022-23
  Fold 3: train on 2000-01..2022-23   -> test on 2023-24
  Fold 4: train on 2000-01..2023-24   -> test on 2024-25
  Fold 5: train on 2000-01..2024-25   -> test on 2025-26
Each fold's test season is strictly in the future relative to its
training data -- this mirrors exactly how the model will actually be
used (train on history, predict a season that hasn't happened yet).

Both the Poisson ratings and the XGBoost model are refit from scratch on
each fold's training data. The rolling-form/Elo FEATURES themselves don't
need to be recomputed per fold -- they were already built sequentially,
match by match, using only past data (see features.py) -- so they're
valid inputs no matter where we draw the train/test boundary.
"""

import numpy as np
import pandas as pd
import xgboost as xgb
from pathlib import Path

from odds_benchmark import brier_score_multiclass, log_loss_multiclass
from poisson_model import fit_ratings, predict_lambdas, outcome_probs_from_lambdas
from ml_model import add_diff_features, FEATURE_COLS

DATA_DIR = Path(__file__).resolve().parent.parent / "data" / "processed"

def _get_seasons_ordered():
    """Derive the full chronological season list from the data itself."""
    df = pd.read_csv(Path(__file__).resolve().parent.parent / "data" / "processed" / "matches_full.csv")
    return sorted(df["Season"].unique(), key=lambda s: int(s.split("-")[0]))


SEASONS_ORDERED = _get_seasons_ordered()


def build_team_log_for_fold(matches: pd.DataFrame) -> pd.DataFrame:
    """Local import to avoid circular import with features.py at module load."""
    from features import build_team_match_log
    return build_team_match_log(matches)


def run_poisson_fold(train: pd.DataFrame, test: pd.DataFrame) -> tuple:
    train_log = build_team_log_for_fold(train)
    model = fit_ratings(train_log)

    preds = test.apply(
        lambda row: predict_lambdas(model, row["HomeTeam"], row["AwayTeam"]),
        axis=1, result_type="expand"
    )
    probs = pd.DataFrame(preds).apply(
        lambda row: outcome_probs_from_lambdas(row[0], row[1]),
        axis=1, result_type="expand"
    ).values

    actual = np.select(
        [test["FTHG"] > test["FTAG"], test["FTHG"] == test["FTAG"]], [0, 1], default=2
    )
    return brier_score_multiclass(probs, actual), log_loss_multiclass(probs, actual)


def run_xgb_fold(train: pd.DataFrame, test: pd.DataFrame, all_cols: list) -> tuple:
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
    probs = model.predict_proba(test_x)
    return brier_score_multiclass(probs, actual), log_loss_multiclass(probs, actual)


def run_naive_fold(train: pd.DataFrame, test: pd.DataFrame) -> tuple:
    naive_probs_train = np.array([
        (train["FTR"] == "H").mean(), (train["FTR"] == "D").mean(), (train["FTR"] == "A").mean(),
    ])
    probs = np.tile(naive_probs_train, (len(test), 1))
    actual = np.select(
        [test["FTHG"] > test["FTAG"], test["FTHG"] == test["FTAG"]], [0, 1], default=2
    )
    return brier_score_multiclass(probs, actual), log_loss_multiclass(probs, actual)


def main():
    matches = pd.read_csv(DATA_DIR / "matches_full.csv")
    matches["Date"] = pd.to_datetime(matches["Date"])
    matches = add_diff_features(matches)
    all_feature_cols = FEATURE_COLS + [
        "form_points_diff", "form_goals_for_diff", "form_goals_against_diff", "rest_days_diff",
    ]

    # Test on the same 5 recent seasons as the original (smaller-history) CV run,
    # so results are directly comparable -- but now train uses ALL preceding
    # history back to 2000-01, not just the last few seasons.
    test_seasons_of_interest = SEASONS_ORDERED[-5:]

    results = []
    for test_season in test_seasons_of_interest:
        i = SEASONS_ORDERED.index(test_season)
        train_seasons = SEASONS_ORDERED[:i]

        train = matches[matches["Season"].isin(train_seasons)]
        test = matches[matches["Season"] == test_season]

        naive_brier, naive_ll = run_naive_fold(train, test)
        poisson_brier, poisson_ll = run_poisson_fold(train, test)
        xgb_brier, xgb_ll = run_xgb_fold(train, test, all_feature_cols)

        results.append({
            "fold": f"train={train_seasons[0]}..{train_seasons[-1]} / test={test_season}",
            "test_season": test_season,
            "n_train": len(train),
            "n_test": len(test),
            "naive_brier": naive_brier, "naive_logloss": naive_ll,
            "poisson_brier": poisson_brier, "poisson_logloss": poisson_ll,
            "xgb_brier": xgb_brier, "xgb_logloss": xgb_ll,
        })
        print(f"Fold done: test={test_season} (train n={len(train)}, test n={len(test)})")

    results_df = pd.DataFrame(results)

    print("\n" + "=" * 100)
    print("PER-FOLD RESULTS (Brier score, lower is better)")
    print("=" * 100)
    print(results_df[["test_season", "naive_brier", "poisson_brier", "xgb_brier"]]
          .rename(columns={"test_season": "test season"})
          .to_string(index=False, float_format=lambda x: f"{x:.4f}"))

    print("\n" + "=" * 100)
    print("AVERAGE ACROSS ALL FOLDS +/- STD DEV (this is the trustworthy number)")
    print("=" * 100)
    for model_name in ["naive", "poisson", "xgb"]:
        b = results_df[f"{model_name}_brier"]
        ll = results_df[f"{model_name}_logloss"]
        print(f"{model_name:<10} Brier: {b.mean():.4f} (+/- {b.std():.4f})   "
              f"Log loss: {ll.mean():.4f} (+/- {ll.std():.4f})")

    results_df.to_csv(DATA_DIR / "cv_results.csv", index=False)
    print(f"\nSaved fold-by-fold results to cv_results.csv")


if __name__ == "__main__":
    main()
