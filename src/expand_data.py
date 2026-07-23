"""
Expand the training data from 6 seasons (1,900 rows) to 25+ seasons
(~9,800 rows) by pulling in the full history from the xgabora mirror
(2000-01 through 2024-25), then appending our already-fetched 2025-26
season on top.

This directly targets the overfitting problem flagged earlier: XGBoost
with 19 features on 1,900 rows was noisy. 5x the training data should
let it (and the hyperparameter search) generalize more reliably.

Caveat worth flagging: the Premier League itself has changed a lot since
2000 (back-pass rule aside, tactics, fitness, VAR post-2019, etc). More
history isn't free -- there's a real bias/variance tradeoff between "more
rows" and "rows that reflect how the game is played today." We keep all
25 seasons for now since tree models can implicitly learn recency
patterns via the Elo/form features, but this is worth revisiting if
performance on recent seasons doesn't improve.
"""

import pandas as pd
from pathlib import Path

RAW_DIR = Path(__file__).resolve().parent.parent / "data" / "raw"
HISTORY_SOURCE = Path("/home/claude/Club-Football-Match-Data-2000-2025-main/data/Matches.csv")

RENAME_MAP = {
    "MatchDate": "Date",
    "FTHome": "FTHG",
    "FTAway": "FTAG",
    "FTResult": "FTR",
    "HTHome": "HTHG",
    "HTAway": "HTAG",
    "HTResult": "HTR",
    "HomeShots": "HS",
    "AwayShots": "AS",
    "HomeTarget": "HST",
    "AwayTarget": "AST",
    "HomeFouls": "HF",
    "AwayFouls": "AF",
    "HomeCorners": "HC",
    "AwayCorners": "AC",
    "HomeYellow": "HY",
    "AwayYellow": "AY",
    "HomeRed": "HR",
    "AwayRed": "AR",
}

MATCH_COLS = ["Date", "HomeTeam", "AwayTeam", "FTHG", "FTAG", "FTR", "HTHG", "HTAG", "HTR",
              "HS", "AS", "HST", "AST", "HF", "AF", "HC", "AC", "HY", "AY", "HR", "AR"]
ODDS_COLS = ["Date", "HomeTeam", "AwayTeam", "FTHG", "FTAG", "OddHome", "OddDraw", "OddAway"]


def season_label(date: pd.Timestamp) -> str:
    """Premier League season runs Aug->May. Aug 2005 -> May 2006 = '2005-06'."""
    if date.month >= 7:
        start_year = date.year
    else:
        start_year = date.year - 1
    return f"{start_year}-{str(start_year + 1)[-2:]}"


def build_history() -> tuple:
    df = pd.read_csv(HISTORY_SOURCE, low_memory=False)
    pl = df[df["Division"] == "E0"].copy()
    pl["MatchDate"] = pd.to_datetime(pl["MatchDate"])
    pl = pl.rename(columns=RENAME_MAP)
    pl["Season"] = pl["Date"].apply(season_label)
    # the source mirror itself is inconsistent for this one team --
    # it used "Nott'm Forest" (apostrophe) just for the 2024-25 season
    # and "Nottm Forest" everywhere else. Standardize to avoid splitting
    # this team's Elo/form history across two identities.
    pl["HomeTeam"] = pl["HomeTeam"].replace({"Nott'm Forest": "Nottm Forest"})
    pl["AwayTeam"] = pl["AwayTeam"].replace({"Nott'm Forest": "Nottm Forest"})

    matches = pl[MATCH_COLS + ["Season"]].copy()
    odds = pl[ODDS_COLS].dropna(subset=["OddHome", "OddDraw", "OddAway"]).copy()

    return matches, odds


def load_current_season() -> pd.DataFrame:
    """Our already-fetched 2025-26 season (no odds available for it yet)."""
    current = pd.read_csv(RAW_DIR / "E0_2526.csv")
    current["Date"] = pd.to_datetime(current["Date"])
    current["Season"] = "2025-26"
    # Standardize to match the historical mirror's naming convention
    # ("Nottm Forest", no apostrophe) -- otherwise this team's Elo/form
    # history gets split across two team identities.
    current["HomeTeam"] = current["HomeTeam"].replace({"Nott'm Forest": "Nottm Forest"})
    current["AwayTeam"] = current["AwayTeam"].replace({"Nott'm Forest": "Nottm Forest"})
    # align columns (drop any extras like Referee that older source lacks)
    return current[[c for c in MATCH_COLS if c in current.columns] + ["Season"]]


def main():
    history_matches, history_odds = build_history()
    current = load_current_season()

    all_matches = pd.concat([history_matches, current], ignore_index=True)
    all_matches = all_matches.sort_values("Date").reset_index(drop=True)

    print(f"Total matches: {len(all_matches)}")
    print(f"Seasons: {all_matches['Season'].nunique()}  "
          f"({all_matches['Season'].min()} to {all_matches['Season'].max()})")
    print(f"Date range: {all_matches['Date'].min().date()} to {all_matches['Date'].max().date()}")
    print(f"Matches with odds available: {len(history_odds)}")

    all_matches.to_csv(RAW_DIR / "E0_full_history_matches.csv", index=False)
    history_odds.to_csv(RAW_DIR / "E0_full_history_odds.csv", index=False)
    print("\nSaved E0_full_history_matches.csv and E0_full_history_odds.csv")


if __name__ == "__main__":
    main()
