import argparse
from datetime import datetime, timezone
from pathlib import Path

from . import ledger
from .data import load_races
from .model import STAGES
from .report import STAGE_NAMES, build_report, summary_table
from .scoring import backtest, summarise


def update(root, races, now):
    upcoming = [r for r in races if r.start > now]
    if upcoming:
        race = upcoming[0]
        for stage in STAGES:
            try:
                ledger.lock(root, race, races, stage, now)
                print(f"{race.id} {race.name} ({stage}): saved")
            except ledger.NotReady as reason:
                print(f"{race.id} {race.name} ({stage}): {reason}")
    else:
        print("No upcoming race on the calendar.")
    scores = ledger.score_all(root, races)
    report = build_report(ledger.load_predictions(root), scores)
    (Path(root) / "REPORT.md").write_text(report)
    print(f"Scored predictions: {len(scores)}")


def show_backtest(races, first_season):
    for stage in STAGES:
        rows = backtest(races, stage, first_season)
        groups = [(f"{first_season} onwards", rows)]
        for season in sorted({r["race"].season for r in rows}):
            groups.append((season, [r for r in rows if r["race"].season == season]))
        for label, group in groups:
            if group:
                print(f"\n{STAGE_NAMES[stage]}, {label}: {len(group)} races")
                print("\n".join(summary_table(summarise(group), stage)))


def main(argv=None):
    parser = argparse.ArgumentParser(prog="f1predict")
    parser.add_argument("--cache", default=".cache/f1")
    commands = parser.add_subparsers(dest="command", required=True)
    command = commands.add_parser("update", help="save, score and report")
    command.add_argument("--ledger", default="ledger")
    command = commands.add_parser("backtest", help="replay past races")
    command.add_argument("--from-season", type=int, default=2023)
    args = parser.parse_args(argv)

    races = load_races(args.cache, datetime.now(timezone.utc))
    if args.command == "update":
        # Read the clock again: downloading may have run past a deadline.
        update(args.ledger, races, datetime.now(timezone.utc))
    else:
        show_backtest(races, args.from_season)
    return 0
