"""
Parse the official 2026/27 Premier League fixture list (fetched from
premierleague.com) into a clean CSV: Date, HomeTeam, AwayTeam -- with
team names mapped to match the naming convention already used in our
historical dataset (matches_full.csv), so features.py/prediction code
can join on team name without any extra handling.
"""

import re
from datetime import datetime
import pandas as pd
from pathlib import Path

RAW_DIR = Path(__file__).resolve().parent.parent / "data" / "raw"

# premierleague.com full name -> our historical dataset's short name
TEAM_NAME_MAP = {
    "Arsenal": "Arsenal",
    "Aston Villa": "Aston Villa",
    "AFC Bournemouth": "Bournemouth",
    "Brentford": "Brentford",
    "Brighton & Hove Albion": "Brighton",
    "Chelsea": "Chelsea",
    "Coventry City": "Coventry",
    "Crystal Palace": "Crystal Palace",
    "Everton": "Everton",
    "Fulham": "Fulham",
    "Hull City": "Hull",
    "Ipswich Town": "Ipswich",
    "Leeds United": "Leeds",
    "Liverpool": "Liverpool",
    "Manchester City": "Man City",
    "Manchester United": "Man United",
    "Newcastle United": "Newcastle",
    "Nottingham Forest": "Nottm Forest",
    "Sunderland": "Sunderland",
    "Tottenham Hotspur": "Tottenham",
}

MONTHS = ("January", "February", "March", "April", "May", "June", "July",
          "August", "September", "October", "November", "December")

DATE_HEADER_RE = re.compile(
    r"^\*\*(?:Mon|Tues|Wednes|Thurs|Fri|Satur|Sun)day (\d{1,2}) (" + "|".join(MONTHS) + r")(?: (\d{4}))?\*\*$"
)
MATCH_RE = re.compile(
    r"^(?:\d{2}:\d{2}\s+)?(.+?)\s+v\s+(.+?)(?:\s*\([^)]*\))?\*?\*?$"
)


def parse_fixtures(text: str) -> pd.DataFrame:
    rows = []
    current_date = None

    for line in text.splitlines():
        line = line.strip()
        if not line:
            continue

        header_match = DATE_HEADER_RE.match(line)
        if header_match:
            day, month, year = header_match.groups()
            year = int(year) if year else _infer_year(month)
            current_date = datetime.strptime(f"{day} {month} {year}", "%d %B %Y")
            continue

        if " v " in line and current_date is not None:
            match = MATCH_RE.match(line)
            if not match:
                continue
            home_raw, away_raw = match.group(1).strip(), match.group(2).strip()
            home = TEAM_NAME_MAP.get(home_raw)
            away = TEAM_NAME_MAP.get(away_raw)
            if home is None or away is None:
                print(f"WARNING: unmapped team name in line: {line!r}")
                continue
            rows.append({"Date": current_date, "HomeTeam": home, "AwayTeam": away})

    return pd.DataFrame(rows)


def _infer_year(month: str) -> int:
    """Headers without an explicit year: Aug-Dec = 2026, Jan-May = 2027."""
    return 2026 if month in MONTHS[6:] else 2027


def main():
    raw_text = (RAW_DIR / "fixtures_2026_27_raw.txt").read_text()
    fixtures = parse_fixtures(raw_text)

    print(f"Parsed {len(fixtures)} fixtures")
    print(f"Date range: {fixtures['Date'].min().date()} to {fixtures['Date'].max().date()}")

    # sanity check: every team should appear exactly 19 home + 19 away = 38 times
    counts = pd.concat([fixtures["HomeTeam"], fixtures["AwayTeam"]]).value_counts()
    print(f"\nTeams: {len(counts)} (expect 20)")
    off_count = counts[counts != 38]
    if len(off_count):
        print("Teams with unexpected fixture counts (expect 38 each):")
        print(off_count)
    else:
        print("All 20 teams have exactly 38 fixtures. Looks correct.")

    fixtures.to_csv(RAW_DIR / "fixtures_2026_27.csv", index=False)
    print(f"\nSaved to fixtures_2026_27.csv")


if __name__ == "__main__":
    main()
