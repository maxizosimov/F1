# F1

Predicts Formula 1 races, saves each prediction before the race, and scores it
against the result.

## Setup

    python3 -m venv .venv
    .venv/bin/pip install -r requirements-dev.txt

## Use

    .venv/bin/python -m f1predict update     # save, score and write the report
    .venv/bin/python -m f1predict backtest   # replay races since 2023
    .venv/bin/python -m pytest               # run the tests

Race data comes from the [Jolpica API](https://github.com/jolpica/jolpica-f1).
The first run takes a few minutes because requests are spaced out to respect its
rate limit. Downloads are cached in `.cache/`.

## How it works

There can be two predictions per race:

- **Before qualifying:** opens three days before qualifying. It uses driver and
  team form, and assumes the same line-up as the previous race.
- **After qualifying:** also uses the qualifying order. It can be saved until
  the scheduled race start.

The model ranks drivers on pace, estimates retirements separately, and simulates
the race 20,000 times. Training only uses races before the one being predicted.

Predictions are compared with a simple alternative: points order before
qualifying, or qualifying order after it. Points order leaves out sprint points.
After qualifying, the alternative's win chances come from how often each
qualifying position has won.

The model does not use weather, practice, sprints, tyres, track history, or grid
penalties. Backtests use today's published data, including any later
corrections, so the saved predictions are the real test.

## Records

- `ledger/predictions/`: saved predictions, never overwritten by the tool
- `ledger/scores/`: scores, recalculated if official results change
- `ledger/REPORT.md`: the running report

## Automatic updates

Once on the default branch, `.github/workflows/update.yml` runs every three
hours. It commits records to the `predictions` branch, which starts as a copy of
the default branch. After that, the `predictions` branch has the latest records.

GitHub may delay scheduled runs. In public repositories it also turns them off
after 60 days without activity, so check the workflow is on before each season.
