"""
Feature engineering for match prediction.

Core design principle: every feature for a given match must only use
information available BEFORE that match kicked off. This is the single
most common source of bugs in sports prediction models (using a team's
end-of-season form to predict an early-season game). We enforce this by
always shifting rolling windows by 1 before merging back onto the match.

Features built here:
  - Rolling form (last N matches): points, goals scored, goals conceded,
    shots, shots on target -- computed separately for "team's home games"
    and "team's away games" since home/away performance differs a lot.
  - Rest days: days since each team's previous match (fatigue proxy).
  - Elo rating: a single evolving strength number per team, updated match
    by match, with a home-advantage adjustment baked into the expected
    score calculation.
"""

import pandas as pd
import numpy as np
from load_data import load_all_seasons, basic_clean

ROLLING_WINDOW = 5  # "form over last N matches" -- 5 is a common choice,
                     # short enough to reflect current form, long enough
                     # to smooth out one-off results


def build_team_match_log(df: pd.DataFrame) -> pd.DataFrame:
    """
    Turn one row per match into two rows per match (one per team's
    perspective). This "long format" makes rolling/form features far
    easier to compute correctly.
    """
    home = pd.DataFrame({
        "Date": df["Date"],
        "Season": df["Season"],
        "Team": df["HomeTeam"],
        "Opponent": df["AwayTeam"],
        "IsHome": True,
        "GoalsFor": df["FTHG"],
        "GoalsAgainst": df["FTAG"],
        "Shots": df["HS"],
        "ShotsOnTarget": df["HST"],
        "Corners": df["HC"],
    })
    away = pd.DataFrame({
        "Date": df["Date"],
        "Season": df["Season"],
        "Team": df["AwayTeam"],
        "Opponent": df["HomeTeam"],
        "IsHome": False,
        "GoalsFor": df["FTAG"],
        "GoalsAgainst": df["FTHG"],
        "Shots": df["AS"],
        "ShotsOnTarget": df["AST"],
        "Corners": df["AC"],
    })

    log = pd.concat([home, away], ignore_index=True)
    log["Points"] = np.select(
        [log["GoalsFor"] > log["GoalsAgainst"], log["GoalsFor"] == log["GoalsAgainst"]],
        [3, 1],
        default=0,
    )
    log = log.sort_values(["Team", "Date"]).reset_index(drop=True)
    return log


def add_rolling_form(log: pd.DataFrame, window: int = ROLLING_WINDOW) -> pd.DataFrame:
    """
    Add rolling-average features per team. shift(1) is the critical line:
    it excludes the current match from its own rolling window, so the
    feature for match N only reflects matches 1..N-1.
    """
    log = log.sort_values(["Team", "Date"]).copy()
    grp = log.groupby("Team", group_keys=False)

    for col, new_name in [
        ("Points", "form_points"),
        ("GoalsFor", "form_goals_for"),
        ("GoalsAgainst", "form_goals_against"),
        ("Shots", "form_shots"),
        ("ShotsOnTarget", "form_shots_on_target"),
    ]:
        log[new_name] = grp[col].transform(
            lambda s: s.shift(1).rolling(window, min_periods=1).mean()
        )

    # rest days: days since this team's previous match
    log["prev_match_date"] = grp["Date"].shift(1)
    log["rest_days"] = (log["Date"] - log["prev_match_date"]).dt.days

    # season-to-date games played (small early-season sample size signal --
    # form over 5 games means less in game week 2 than game week 30)
    log["games_played_this_season"] = (
        log.groupby(["Team", "Season"]).cumcount()
    )

    return log


def add_elo_ratings(df: pd.DataFrame, k: int = 20, home_advantage: int = 60,
                     start_rating: int = 1500) -> pd.DataFrame:
    """
    Simple Elo rating system, updated match by match in chronological order.
    - home_advantage: rating points added to home team's rating ONLY for
      the purpose of calculating expected score (doesn't persist).
    - k: how much a single result moves a team's rating. Higher = ratings
      react faster to recent results but are noisier.
    Returns the original match-level df with pre-match elo for both teams
    added as columns (pre-match, so no lookahead).
    """
    df = df.sort_values("Date").reset_index(drop=True).copy()
    elo = {}

    home_elo_pre, away_elo_pre = [], []

    for _, row in df.iterrows():
        h, a = row["HomeTeam"], row["AwayTeam"]
        h_elo = elo.get(h, start_rating)
        a_elo = elo.get(a, start_rating)

        home_elo_pre.append(h_elo)
        away_elo_pre.append(a_elo)

        # expected score using logistic curve, with home advantage folded in
        expected_home = 1 / (1 + 10 ** ((a_elo - (h_elo + home_advantage)) / 400))

        if row["FTHG"] > row["FTAG"]:
            actual_home = 1.0
        elif row["FTHG"] == row["FTAG"]:
            actual_home = 0.5
        else:
            actual_home = 0.0

        elo[h] = h_elo + k * (actual_home - expected_home)
        elo[a] = a_elo + k * ((1 - actual_home) - (1 - expected_home))

    df["home_elo_pre"] = home_elo_pre
    df["away_elo_pre"] = away_elo_pre
    df["elo_diff"] = df["home_elo_pre"] - df["away_elo_pre"]

    return df


def build_match_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Full pipeline: match-level df -> team-match log -> rolling features ->
    merge back onto match-level -> add Elo. Output is one row per match
    with home_ and away_ prefixed features, ready for modeling.
    """
    log = build_team_match_log(df)
    log = add_rolling_form(log)

    feature_cols = [
        "form_points", "form_goals_for", "form_goals_against",
        "form_shots", "form_shots_on_target", "rest_days",
        "games_played_this_season",
    ]

    home_feats = log[log["IsHome"]][["Date", "Team"] + feature_cols].rename(
        columns={"Team": "HomeTeam", **{c: f"home_{c}" for c in feature_cols}}
    )
    away_feats = log[~log["IsHome"]][["Date", "Team"] + feature_cols].rename(
        columns={"Team": "AwayTeam", **{c: f"away_{c}" for c in feature_cols}}
    )

    out = df.merge(home_feats, on=["Date", "HomeTeam"], how="left")
    out = out.merge(away_feats, on=["Date", "AwayTeam"], how="left")
    out = add_elo_ratings(out)

    return out


if __name__ == "__main__":
    matches = basic_clean(load_all_seasons())
    featured = build_match_features(matches)

    print(f"Built features for {len(featured)} matches")
    print("\nNew feature columns:")
    new_cols = [c for c in featured.columns if c not in matches.columns]
    print(new_cols)

    print("\nSample (recent matches, key features only):")
    sample_cols = [
        "Date", "HomeTeam", "AwayTeam", "FTR",
        "home_form_points", "away_form_points",
        "home_elo_pre", "away_elo_pre", "elo_diff",
        "home_rest_days", "away_rest_days",
    ]
    print(featured[sample_cols].tail(8).to_string(index=False))

    print("\nMissing values in feature columns (expect some at each team's season start):")
    print(featured[new_cols].isna().sum())

    out_path = "../data/processed/matches_with_features.csv"
    featured.to_csv(out_path, index=False)
    print(f"\nSaved to {out_path}")
