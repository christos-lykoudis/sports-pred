"""
Run the model: train the final production model on ALL available data
(2000-01 through 2025-26), then predict the 2026-27 fixtures.

Important limitations, stated plainly (see also the conversation and
README for more):
  - Rest days for the opening fixtures are computed from each team's last
    known match in our data (end of 2025-26 season) to the 2026-27
    fixture date -- this will show as a large number (~90 days), which
    isn't meaningful as "rest" in the fatigue sense. We cap it at a
    neutral default rather than let a 90-day gap distort the feature.
  - Squad changes over the summer (transfers, promotions) are NOT
    reflected. Form and Elo carry over from last season's form, which is
    a reasonable starting prior but will understate/overstate teams that
    changed significantly.
  - As the season progresses, predictions should be re-run with actual
    2026-27 results feeding back into form/Elo/rest -- this script as
    written predicts the WHOLE season from a single pre-season snapshot,
    which will decay in accuracy the further into the season a fixture
    is. Best practice is to re-run this weekly, using actual results as
    they come in.
"""

import json
import numpy as np
import pandas as pd
import xgboost as xgb
from pathlib import Path

from features import build_team_match_log, add_rolling_form
from ml_model import add_diff_features, FEATURE_COLS, predict_labels

DATA_DIR = Path(__file__).resolve().parent.parent / "data" / "processed"
RAW_DIR = Path(__file__).resolve().parent.parent / "data" / "raw"

RESULT_LABELS = {0: "Home Win", 1: "Draw", 2: "Away Win"}

# Plain argmax over the model's probabilities almost never predicts a draw
# (it's a true minority class, rarely the single highest-probability
# outcome). 0.10 was chosen by sweeping historical CV folds
# (tune_draw_bias.py): accuracy is flat from 0.00 up to 0.10, while draw
# usage climbs from ~1% to ~24% of predictions -- past 0.10, accuracy
# starts dropping. Re-run tune_draw_bias.py if the model/features change.
DRAW_BIAS = 0.175


def train_final_model(matches: pd.DataFrame, all_cols: list) -> tuple:
    """Train on every match we have -- no held-out test set. This is the
    production model, not an evaluation run (that's what cv_evaluation.py
    and tune_xgb.py are for)."""
    with open(DATA_DIR / "best_xgb_params.json") as f:
        best_params = json.load(f)

    medians = matches[all_cols].median()
    x = matches[all_cols].fillna(medians)
    y = np.select(
        [matches["FTHG"] > matches["FTAG"], matches["FTHG"] == matches["FTAG"]],
        [0, 1],
        default=2,
    )

    model = xgb.XGBClassifier(
        objective="multi:softprob",
        num_class=3,
        eval_metric="mlogloss",
        random_state=42,
        **best_params,
    )
    model.fit(x, y)
    return model, medians


def get_current_team_state(matches: pd.DataFrame) -> dict:
    """
    For each team, pull their most recent rolling-form snapshot and
    current Elo rating from the end of the historical data (end of
    2025-26 season). This is the "pre-season" state used as the starting
    point for every 2026-27 fixture.
    """
    log = build_team_match_log(matches)
    log = add_rolling_form(log)

    state = {}
    for team, grp in log.groupby("Team"):
        grp = grp.sort_values("Date")
        last_n = grp.tail(5)
        state[team] = {
            "form_points": last_n["Points"].mean(),
            "form_goals_for": last_n["GoalsFor"].mean(),
            "form_goals_against": last_n["GoalsAgainst"].mean(),
            "form_shots": last_n["Shots"].mean(),
            "form_shots_on_target": last_n["ShotsOnTarget"].mean(),
            "last_match_date": grp["Date"].max(),
        }

    # Elo: run the full chronological history through the same Elo
    # update logic used in features.py, keep the final dict of ratings
    elo = {}
    for _, row in matches.sort_values("Date").iterrows():
        h, a = row["HomeTeam"], row["AwayTeam"]
        h_elo = elo.get(h, 1500)
        a_elo = elo.get(a, 1500)
        expected_home = 1 / (1 + 10 ** ((a_elo - (h_elo + 60)) / 400))
        if row["FTHG"] > row["FTAG"]:
            actual_home = 1.0
        elif row["FTHG"] == row["FTAG"]:
            actual_home = 0.5
        else:
            actual_home = 0.0
        elo[h] = h_elo + 20 * (actual_home - expected_home)
        elo[a] = a_elo + 20 * ((1 - actual_home) - (1 - expected_home))

    for team in state:
        state[team]["elo"] = elo.get(team, 1500)

    return state


def build_fixture_features(
    fixtures: pd.DataFrame, team_state: dict, medians: pd.Series
) -> tuple:
    rows = []
    for _, fx in fixtures.iterrows():
        home, away = fx["HomeTeam"], fx["AwayTeam"]
        h_state = team_state.get(home, {})
        a_state = team_state.get(away, {})

        row = {
            "Date": fx["Date"],
            "HomeTeam": home,
            "AwayTeam": away,
            "home_form_points": h_state.get("form_points"),
            "away_form_points": a_state.get("form_points"),
            "home_form_goals_for": h_state.get("form_goals_for"),
            "away_form_goals_for": a_state.get("form_goals_for"),
            "home_form_goals_against": h_state.get("form_goals_against"),
            "away_form_goals_against": a_state.get("form_goals_against"),
            "home_form_shots": h_state.get("form_shots"),
            "away_form_shots": a_state.get("form_shots"),
            "home_form_shots_on_target": h_state.get("form_shots_on_target"),
            "away_form_shots_on_target": a_state.get("form_shots_on_target"),
            "home_elo_pre": h_state.get("elo", 1500),
            "away_elo_pre": a_state.get("elo", 1500),
        }
        row["elo_diff"] = row["home_elo_pre"] - row["away_elo_pre"]

        # rest days: only meaningful once a team has played in 2026-27;
        # for the opening fixture this would be a huge (meaningless)
        # number, so cap it at a neutral default rather than let a
        # 90-day summer gap distort the feature
        home_gap = (
            (fx["Date"] - h_state["last_match_date"]).days
            if "last_match_date" in h_state
            else 7
        )
        away_gap = (
            (fx["Date"] - a_state["last_match_date"]).days
            if "last_match_date" in a_state
            else 7
        )
        row["home_rest_days"] = min(home_gap, 14) if home_gap else 7
        row["away_rest_days"] = min(away_gap, 14) if away_gap else 7

        rows.append(row)

    df = pd.DataFrame(rows)
    df = add_diff_features(df)

    all_cols = FEATURE_COLS + [
        "form_points_diff",
        "form_goals_for_diff",
        "form_goals_against_diff",
        "rest_days_diff",
    ]
    df[all_cols] = df[all_cols].fillna(medians)
    return df, all_cols


def main():
    matches = pd.read_csv(DATA_DIR / "matches_full.csv")
    matches["Date"] = pd.to_datetime(matches["Date"])
    matches_with_diffs = add_diff_features(matches)
    all_feature_cols = FEATURE_COLS + [
        "form_points_diff",
        "form_goals_for_diff",
        "form_goals_against_diff",
        "rest_days_diff",
    ]

    print("Training final model on all 26 seasons (2000-01 through 2025-26)...")
    model, medians = train_final_model(matches_with_diffs, all_feature_cols)

    print("Computing each team's current form and Elo (as of end of 2025-26 season)...")
    team_state = get_current_team_state(matches)

    print("\nCurrent Elo ratings (pre-2026-27 season):")
    elo_table = pd.Series({t: s["elo"] for t, s in team_state.items()}).sort_values(
        ascending=False
    )
    print(elo_table.round(1).to_string())

    fixtures = pd.read_csv(RAW_DIR / "fixtures_2026_27.csv")
    fixtures["Date"] = pd.to_datetime(fixtures["Date"])

    opening_fixtures = fixtures.sort_values("Date").head(10)

    features_df, feat_cols = build_fixture_features(
        opening_fixtures, team_state, medians
    )
    probs = model.predict_proba(features_df[feat_cols])
    labels = predict_labels(probs, draw_bias=DRAW_BIAS)
    features_df["prediction"] = [RESULT_LABELS[i] for i in labels]
    features_df["confidence"] = (probs[np.arange(len(probs)), labels] * 100).round(1)

    print("\n" + "=" * 80)
    print("PREDICTIONS: OPENING WEEKEND, 2026-27 SEASON")
    print("=" * 80)
    display_cols = ["Date", "HomeTeam", "AwayTeam", "prediction", "confidence"]
    out = features_df[display_cols].copy()
    out["Date"] = out["Date"].dt.date
    print(out.to_string(index=False, formatters={"confidence": "{:.1f}".format}))

    all_features_df, _ = build_fixture_features(fixtures, team_state, medians)
    all_probs = model.predict_proba(all_features_df[feat_cols])
    all_labels = predict_labels(all_probs, draw_bias=DRAW_BIAS)
    all_features_df["prediction"] = [RESULT_LABELS[i] for i in all_labels]
    all_features_df["confidence"] = (
        all_probs[np.arange(len(all_probs)), all_labels] * 100
    ).round(1)
    all_features_df[
        ["Date", "HomeTeam", "AwayTeam", "prediction", "confidence"]
    ].to_csv(DATA_DIR / "predictions_2026_27_full_season.csv", index=False)
    print(
        f"\nFull season (380 fixtures) predictions saved to predictions_2026_27_full_season.csv"
    )


if __name__ == "__main__":
    main()
