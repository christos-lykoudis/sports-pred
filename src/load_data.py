"""
Load and combine raw Premier League season CSVs into a single clean dataframe.

Data source: football-data.co.uk (mirrored via github.com/datasets/football-datasets)
Each row is one match. Columns: Date, HomeTeam, AwayTeam, full-time/half-time goals
and result, referee, shots, shots on target, fouls, corners, cards.
"""

from pathlib import Path
import pandas as pd

RAW_DIR = Path(__file__).resolve().parent.parent / "data" / "raw"

# season code -> human readable season, so we can sort chronologically and
# tag each match with which season it belongs to (needed later for
# time-series splits / avoiding lookahead bias)
SEASON_FILES = {
    "2021": "2020-21",
    "2122": "2021-22",
    "2223": "2022-23",
    "2324": "2023-24",
    "2425": "2024-25",
    "2526": "2025-26",
}


def load_all_seasons() -> pd.DataFrame:
    """
    Load the consolidated full-history file (built by expand_data.py:
    26 seasons, 2000-01 through 2025-26, ~9,790 matches). Falls back to
    the original 6-season files if the expanded file isn't present yet.
    """
    full_history_path = RAW_DIR / "E0_full_history_matches.csv"
    if full_history_path.exists():
        df = pd.read_csv(full_history_path)
        df["Date"] = pd.to_datetime(df["Date"])
        return df.sort_values("Date").reset_index(drop=True)

    frames = []
    for code, season_label in SEASON_FILES.items():
        path = RAW_DIR / f"E0_{code}.csv"
        if not path.exists():
            continue
        df = pd.read_csv(path)
        df["Season"] = season_label
        frames.append(df)

    all_matches = pd.concat(frames, ignore_index=True)
    all_matches["Date"] = pd.to_datetime(all_matches["Date"])
    all_matches = all_matches.sort_values("Date").reset_index(drop=True)

    return all_matches


def basic_clean(df: pd.DataFrame) -> pd.DataFrame:
    """Light cleaning: consistent team name strings, drop any fully-empty rows."""
    df = df.dropna(subset=["HomeTeam", "AwayTeam", "FTHG", "FTAG"]).copy()
    df["HomeTeam"] = df["HomeTeam"].str.strip()
    df["AwayTeam"] = df["AwayTeam"].str.strip()
    return df


if __name__ == "__main__":
    matches = basic_clean(load_all_seasons())
    print(f"Loaded {len(matches)} matches across {matches['Season'].nunique()} seasons")
    print(matches["Season"].value_counts().sort_index())
    print("\nDate range:", matches["Date"].min().date(), "to", matches["Date"].max().date())
    print("\nColumns:", list(matches.columns))
    print("\nSample:")
    print(matches[["Date", "HomeTeam", "AwayTeam", "FTHG", "FTAG", "FTR"]].tail(10))
