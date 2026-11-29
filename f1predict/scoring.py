"""Score predictions against results, and replay past races."""

import numpy as np

from .model import fit, predict, walk

MIN_TRAINING = 30


def rank_metrics(order, actual):
    """Compare a predicted order with the result, for drivers in both."""
    common = set(order) & set(actual)
    predicted = {d: i for i, d in enumerate(d for d in order if d in common)}
    observed = {d: i for i, d in enumerate(d for d in actual if d in common)}
    gaps = np.array([predicted[d] - observed[d] for d in observed], dtype=float)
    n = len(gaps)
    return {
        "mae": float(np.abs(gaps).mean()),
        "spearman": float(1 - 6 * (gaps**2).sum() / (n * (n * n - 1))),
    }


def score(prediction, results):
    actual = [e.driver for e in results if e.started]
    winner, podium = actual[0], set(actual[:3])
    drivers = prediction["drivers"]
    order = [d["driver"] for d in drivers]
    win = {d["driver"]: d["win"] for d in drivers}
    baseline = prediction["baseline"]
    slot = prediction.get("baseline_win")

    def log_loss(probabilities):
        return float(-np.log(max(probabilities.get(winner, 0), 1e-4)))

    # Winner and podium picks come from their own probabilities.
    podium_pick = sorted(drivers, key=lambda d: -d["podium"])[:3]
    return {
        "actual": actual,
        "not_predicted": [d for d in actual if d not in win],
        "model": {
            "winner": int(max(win, key=win.get) == winner),
            "podium": len(podium & {d["driver"] for d in podium_pick}),
            **rank_metrics(order, actual),
            "winner_log_loss": log_loss(win),
        },
        "baseline": {
            "winner": int(baseline[0] == winner),
            "podium": len(podium & set(baseline[:3])),
            **rank_metrics(baseline, actual),
            "winner_log_loss": log_loss(slot) if slot else None,
        },
    }


def summarise(scores):
    summary = {"races": len(scores)}
    for who in ("model", "baseline"):
        summary[who] = {}
        for metric in scores[0][who] if scores else ():
            values = [s[who][metric] for s in scores if s[who][metric] is not None]
            summary[who][metric] = float(np.mean(values)) if values else None
    return summary


def backtest(races, stage, first_season):
    rows = []
    for race, history, examples in walk(races, stage):
        if race.season < first_season or len(examples) < MIN_TRAINING:
            continue
        if stage == "post" and not race.qualifying:
            continue
        prediction = predict(race, history, fit(examples), stage)
        rows.append({"race": race, **score(prediction, race.results)})
    return rows
