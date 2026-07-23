"""
Pull betting odds in and establish the market benchmark.

Why this matters: bookmaker odds already encode a huge amount of
information (team news, form, public perception, sharp money). If our
model can't beat the market's implied probabilities on a proper scoring
rule, it isn't adding predictive value -- it's just fitting noise. This
script computes that benchmark so every future model gets compared
against it, not just against "better than guessing."

Odds source: xgabora/Club-Football-Match-Data-2000-2025 (GitHub), which
mirrors football-data.co.uk. Covers 2000-01 through 2024-25 here (25 full
seasons, ~9,300 matches with odds) -- the 2025-26 season isn't in that
mirror yet, so those matches have no odds and are excluded from the
market benchmark (see expand_data.py for how the full history was built).
"""

import pandas as pd
import numpy as np
from pathlib import Path

RAW_DIR = Path(__file__).resolve().parent.parent / "data" / "raw"


def load_odds() -> pd.DataFrame:
    full_history_path = RAW_DIR / "E0_full_history_odds.csv"
    if full_history_path.exists():
        odds = pd.read_csv(full_history_path)
        odds["Date"] = pd.to_datetime(odds["Date"])
        odds = odds.rename(columns={"OddHome": "OddHome", "OddDraw": "OddDraw", "OddAway": "OddAway"})
        return odds

    odds = pd.read_csv(RAW_DIR / "odds_2020_2025.csv")
    odds["MatchDate"] = pd.to_datetime(odds["MatchDate"])
    odds = odds.rename(columns={"MatchDate": "Date"})
    return odds


def odds_to_implied_prob(odds_df: pd.DataFrame) -> pd.DataFrame:
    """
    Convert decimal odds to implied probabilities, then remove the
    bookmaker's overround (the built-in profit margin) by normalizing
    so the three outcome probabilities sum to 1. Without this step
    you're benchmarking against "odds" not "probabilities" -- the
    overround makes the raw implied probabilities sum to >1 (e.g. 1.05),
    which isn't a fair comparison for scoring rules.
    """
    raw_h = 1 / odds_df["OddHome"]
    raw_d = 1 / odds_df["OddDraw"]
    raw_a = 1 / odds_df["OddAway"]
    overround = raw_h + raw_d + raw_a

    odds_df["prob_home"] = raw_h / overround
    odds_df["prob_draw"] = raw_d / overround
    odds_df["prob_away"] = raw_a / overround
    odds_df["overround_pct"] = (overround - 1) * 100

    return odds_df


def brier_score_multiclass(probs: np.ndarray, actual_idx: np.ndarray) -> float:
    """
    Multi-class Brier score: mean squared distance between the predicted
    probability vector and the one-hot actual outcome. Lower is better.
    0 = perfect, 2 = worst possible (always fully confident and wrong)
    for a 3-class problem with this formulation.
    """
    n = len(probs)
    one_hot = np.zeros_like(probs)
    one_hot[np.arange(n), actual_idx] = 1
    return np.mean(np.sum((probs - one_hot) ** 2, axis=1))


def log_loss_multiclass(probs: np.ndarray, actual_idx: np.ndarray, eps=1e-15) -> float:
    """Lower is better. Penalizes confident wrong predictions heavily."""
    n = len(probs)
    clipped = np.clip(probs, eps, 1 - eps)
    return -np.mean(np.log(clipped[np.arange(n), actual_idx]))


def main():
    odds = load_odds()
    odds = odds_to_implied_prob(odds)

    print("=" * 60)
    print("BOOKMAKER OVERROUND (built-in margin -- sanity check)")
    print("=" * 60)
    print(f"Mean overround: {odds['overround_pct'].mean():.2f}%")
    print("(typically 4-8% for major leagues; this is the 'vig')\n")

    # map FTResult-equivalent: home win / draw / away win, 0/1/2 indices
    result_map = {"H": 0, "D": 1, "A": 2}
    odds["result_idx"] = np.select(
        [odds["FTHG"] > odds["FTAG"], odds["FTHG"] == odds["FTAG"]],
        [0, 1],
        default=2,
    )

    probs = odds[["prob_home", "prob_draw", "prob_away"]].values
    actual = odds["result_idx"].values

    brier = brier_score_multiclass(probs, actual)
    logloss = log_loss_multiclass(probs, actual)

    print("=" * 60)
    print("MARKET BENCHMARK (the bar your model needs to clear)")
    print("=" * 60)
    print(f"Brier score:  {brier:.4f}  (lower is better, 0=perfect)")
    print(f"Log loss:     {logloss:.4f}  (lower is better)")
    print(f"\nBaseline comparison -- a naive model that always predicts the")
    print(f"unconditional class frequencies (H/D/A) would score:")

    naive_probs = np.tile(
        [(actual == 0).mean(), (actual == 1).mean(), (actual == 2).mean()],
        (len(actual), 1),
    )
    naive_brier = brier_score_multiclass(naive_probs, actual)
    naive_logloss = log_loss_multiclass(naive_probs, actual)
    print(f"  Brier: {naive_brier:.4f}   Log loss: {naive_logloss:.4f}")
    print(f"\n=> The market beats the naive baseline by "
          f"{(naive_brier - brier) / naive_brier * 100:.1f}% (Brier) -- "
          f"that gap is exactly the 'information' priced into odds that "
          f"your model needs to extract from form/Elo/stats to match or beat it.")

    odds.to_csv(RAW_DIR.parent / "processed" / "odds_with_implied_prob.csv", index=False)


if __name__ == "__main__":
    main()
