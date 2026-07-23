# Premier League Prediction Model — Current State

Last updated: this session (26-season historical dataset, tuned XGBoost model,
2026-27 fixtures pipeline).

## Setup (fresh clone / new machine)

```bash
cd sports_predictor
python3 -m venv venv
source venv/bin/activate        # Windows: venv\Scripts\activate
pip install -r requirements.txt
```

Everything below assumes you `cd src` first, since scripts use relative
paths (`../data/...`) and import each other directly (no package install
needed — just run scripts from inside `src/`).

## Data

- **26 seasons** of Premier League match data: 2000-01 through 2025-26 (9,790 matches).
- Match stats (goals, shots, corners, cards) + betting odds (2000-01 through 2024-25;
  2025-26 has no odds yet — that source hasn't updated).
- Sources: `github.com/datasets/football-datasets` (recent seasons, match stats)
  and `github.com/xgabora/Club-Football-Match-Data-2000-2025` (full history + odds).
- **2026-27 fixture list**: all 380 matches, pulled from premierleague.com
  (released June 19, 2026). See `parse_fixtures.py`.
- See `expand_data.py` for exactly how the historical data was combined.

## Pipeline (run in this order to rebuild from scratch)

```bash
cd src
python3 load_data.py          # sanity-check the combined dataset loads
python3 expand_data.py        # builds the 26-season history + odds files
python3 features.py           # rolling form, rest days, Elo (point-in-time correct)
python3 odds_benchmark.py     # market benchmark (implied probs, Brier/log loss)
# merge odds into features (currently a one-off inline step — see conversation
# history or re-run the merge snippet from odds into matches_full.csv)
python3 poisson_model.py      # classic attack/defense Poisson baseline
python3 ml_model.py           # XGBoost on form/Elo/rest features
python3 cv_evaluation.py      # rolling-origin CV -- the trustworthy numbers
python3 tune_xgb.py           # hyperparameter search (tuned params saved to json)
python3 stack_model.py        # Poisson probs stacked into XGBoost
python3 parse_fixtures.py     # parse the 2026-27 fixture list into a clean CSV
python3 predict_fixtures.py   # train final model, predict all 380 fixtures
```

`predict_fixtures.py` is the one to run when you just want fresh predictions
(it retrains on everything and doesn't need the eval scripts re-run first).

## Known gotcha: team name consistency

We hit a real bug mid-project: **"Nott'm Forest" vs "Nottm Forest"** were
treated as two different teams after combining data sources, silently
splitting that team's Elo/form history. Fixed in `expand_data.py` and
`parse_fixtures.py`. If you add new data sources later, always check
`sorted(set(df['HomeTeam']) | set(df['AwayTeam']))` for near-duplicate
spellings before trusting anything downstream.



## Current results (rolling-origin CV, 5 recent test seasons, full history as training data)

| Model | Average Brier score | vs. naive baseline |
|---|---|---|
| Naive (frequency baseline) | 0.6470 | — |
| Poisson (attack/defense) | 0.6097 | -5.8% |
| **XGBoost (tuned)** | **0.5825** | **-10.0%** |
| Stacked (Poisson + XGBoost) | ~0.586 | -9.5% |
| Market benchmark (bookmaker odds) | ~0.571 | -11.8% |

**Best model right now: tuned XGBoost alone**, using form (last 5 matches), Elo ratings,
and rest days. It's within ~0.011 Brier of the betting market on average — close, not
beaten yet. Tuned hyperparameters are saved in `data/processed/best_xgb_params.json`.

**2026-27 predictions**: `predict_fixtures.py` trains a final model on all 26 seasons
and predicts all 380 fixtures. See `data/processed/predictions_2026_27_full_season.csv`.

## Known gaps / honest limitations

- **Pre-season snapshot only** — predictions use each team's form/Elo as of the end
  of 2025-26. Accuracy will decay as the season progresses unless re-run weekly with
  actual 2026-27 results feeding back in.
- **No Champions League / European data** — Elo and form are Premier-League-only.
  See conversation for the design discussion on shared vs. per-competition Elo.
- **Squad changes over summer aren't reflected** — Elo/form carry over from last
  season, but transfers and promotions aren't accounted for.
- **High season-to-season variance** — Brier scores swing meaningfully year to year
  (see `cv_results.csv`) — don't over-read a single season's result either way.
- **2025-26 has no market benchmark comparison** — that odds source hasn't been
  updated with this season yet.

## Folder structure

```
sports_predictor/
├── data/
│   ├── raw/           # source CSVs (match data + odds)
│   └── processed/     # engineered features, model outputs, CV results
└── src/               # all pipeline code, described above
```
