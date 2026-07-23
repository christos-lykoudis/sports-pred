"""
First-pass exploratory analysis of the combined Premier League dataset.
Answers questions that matter before any modeling: is home advantage real
and stable, how are goals distributed (do we need Poisson, negative binomial,
something else), are team names consistent across seasons, is anything missing.
"""

import pandas as pd
from load_data import load_all_seasons, basic_clean

pd.set_option("display.width", 120)


def main():
    df = basic_clean(load_all_seasons())

    print("=" * 60)
    print("1. MISSING DATA CHECK")
    print("=" * 60)
    missing = df.isna().sum()
    print(missing[missing > 0] if missing.sum() else "No missing values in any column.")

    print("\n" + "=" * 60)
    print("2. TEAM NAME CONSISTENCY (promoted/relegated teams will vary by season)")
    print("=" * 60)
    all_teams = sorted(set(df["HomeTeam"]) | set(df["AwayTeam"]))
    print(f"{len(all_teams)} distinct team names across {df['Season'].nunique()} seasons:")
    print(all_teams)

    print("\n" + "=" * 60)
    print("3. RESULT DISTRIBUTION (home / draw / away)")
    print("=" * 60)
    print(df["FTR"].value_counts(normalize=True).round(3))

    print("\n" + "=" * 60)
    print("4. HOME ADVANTAGE OVER TIME (home win % by season)")
    print("=" * 60)
    home_win_by_season = (
        df.groupby("Season")["FTR"].apply(lambda x: (x == "H").mean()).round(3)
    )
    print(home_win_by_season)

    print("\n" + "=" * 60)
    print("5. GOAL DISTRIBUTIONS (mean and variance -- checks Poisson assumption)")
    print("=" * 60)
    for col, label in [("FTHG", "Home goals"), ("FTAG", "Away goals")]:
        mean_, var_ = df[col].mean(), df[col].var()
        print(f"{label}: mean={mean_:.3f}, variance={var_:.3f}, "
              f"var/mean ratio={var_/mean_:.3f}  (ratio near 1.0 = good Poisson fit)")

    print("\n" + "=" * 60)
    print("6. GOALS PER MATCH BY SEASON (checking for scoring trend/inflation)")
    print("=" * 60)
    df["total_goals"] = df["FTHG"] + df["FTAG"]
    print(df.groupby("Season")["total_goals"].mean().round(2))

    print("\n" + "=" * 60)
    print("7. SHOTS -> GOALS CONVERSION (sanity check on shot quality data)")
    print("=" * 60)
    home_conv = (df["FTHG"].sum() / df["HS"].sum()) * 100
    away_conv = (df["FTAG"].sum() / df["AS"].sum()) * 100
    print(f"Home shot->goal conversion: {home_conv:.1f}%")
    print(f"Away shot->goal conversion: {away_conv:.1f}%")


if __name__ == "__main__":
    main()
