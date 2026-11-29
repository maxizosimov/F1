"""Saved predictions. Once written, a prediction is never changed."""

import json
from datetime import timedelta
from pathlib import Path

from .model import VERSION, predict_next
from .scoring import score

PRE_WINDOW = timedelta(days=3)
RESULT_WAIT = timedelta(days=3)
MIN_FIELD = 18


class NotReady(Exception):
    """The prediction cannot be saved right now."""


def prediction_path(root, race, stage):
    return Path(root) / "predictions" / f"{race.slug}-{stage}.json"


def check_ready(race, races, stage, now):
    if now >= race.start:
        raise NotReady("the race has already started")
    if race.results:
        raise NotReady("results are already published")
    earlier = [r for r in races if r.key < race.key and not r.results]
    if any(now < r.start + RESULT_WAIT for r in earlier):
        raise NotReady("waiting for the previous race's results")
    if stage == "post":
        if len(race.qualifying) < MIN_FIELD:
            raise NotReady("qualifying results are not complete yet")
        return
    deadline = race.quali_start
    if deadline is None:
        raise NotReady("the qualifying time is unknown")
    if now >= deadline or race.qualifying:
        raise NotReady("qualifying has already started")
    if now < deadline - PRE_WINDOW:
        raise NotReady("too early; opens three days before qualifying")


def lock(root, race, races, stage, now):
    path = prediction_path(root, race, stage)
    if path.exists():
        raise NotReady("already saved")
    check_ready(race, races, stage, now)
    used = [r for r in races if r.key < race.key and r.results]
    record = {
        "season": race.season,
        "round": race.round,
        "race": race.name,
        "stage": stage,
        "race_start": race.start.isoformat(),
        "saved_at": now.isoformat(timespec="seconds"),
        "model_version": VERSION,
        "data_through": used[-1].id,
        **predict_next(race, races, stage),
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    # "x" refuses to overwrite, even if two runs overlap.
    with path.open("x") as file:
        file.write(json.dumps(record, indent=2) + "\n")
    return record


def load_predictions(root):
    paths = (Path(root) / "predictions").glob("*.json")
    records = [json.loads(p.read_text()) for p in paths]
    return sorted(records, key=lambda r: (r["race_start"], r["stage"]))


def score_all(root, races):
    """Score every finished race again, so later result changes are picked up."""
    by_name = {(r.season, r.name): r for r in races}
    folder = Path(root) / "scores"
    folder.mkdir(parents=True, exist_ok=True)
    scored = []
    for record in load_predictions(root):
        race = by_name.get((record["season"], record["race"]))
        if race is None or len(race.results) < MIN_FIELD:
            continue
        row = {
            "season": race.season,
            "round": race.round,
            "race": race.name,
            "stage": record["stage"],
            "model_version": record["model_version"],
            **score(record, race.results),
        }
        path = folder / f"{race.slug}-{record['stage']}.json"
        path.write_text(json.dumps(row, indent=2) + "\n")
        scored.append(row)
    return scored
