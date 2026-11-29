"""Race model: pace ranking (Plackett-Luce) plus a separate retirement model.

Every feature for a race is built only from earlier races, plus that race's
qualifying order in the "post" stage. Starting grids are never used, because
penalties can be applied after a prediction has been saved.
"""

from collections import defaultdict

import numpy as np

VERSION = "1"
STAGES = ("pre", "post")  # before and after qualifying

# Fixed up front rather than tuned on the backtest.
FORM_DECAY = 0.85
SEASON_CARRYOVER = 0.35
FORM_PRIOR = 1.0
RACE_HALF_LIFE = 40
L2 = 1.0
DNF_PRIOR = 20.0
SIMULATIONS = 20000


class Average:
    """A decaying average that starts at a neutral value."""

    def __init__(self):
        self.total = 0.0
        self.weight = 0.0

    def add(self, value):
        self.total = self.total * FORM_DECAY + value
        self.weight = self.weight * FORM_DECAY + 1

    def fade(self):
        self.total *= SEASON_CARRYOVER
        self.weight *= SEASON_CARRYOVER

    def value(self):
        return self.total / (self.weight + FORM_PRIOR)


def spread(index, size):
    """Map first..last onto +1..-1."""
    return 1 - 2 * index / max(size - 1, 1)


class History:
    """Everything known after the races added so far."""

    def __init__(self):
        self.season = None
        self.form = defaultdict(Average)
        self.points = defaultdict(float)
        self.last_points = {}
        self.entries = []
        self.starts = defaultdict(float)
        self.dnfs = defaultdict(float)
        self.slot_wins = defaultdict(int)
        self.slot_starts = defaultdict(int)

    def start_season(self, season):
        if self.season is not None and season != self.season:
            for average in self.form.values():
                average.fade()
            self.last_points = dict(self.points)
            self.points.clear()
        self.season = season

    def add(self, race):
        self.start_season(race.season)
        for kind, order in (
            ("quali", race.qualifying),
            ("race", [e for e in race.results if e.classified]),
        ):
            teams = defaultdict(list)
            for index, entry in enumerate(order):
                score = spread(index, len(order))
                self.form[kind, "driver", entry.driver].add(score)
                teams[entry.team].append(score)
            for team, scores in teams.items():
                self.form[kind, "team", team].add(float(np.mean(scores)))
        for entry in race.results:
            self.points[entry.driver] += entry.points
            if entry.started:
                for key in ("all", entry.driver):
                    self.starts[key] += 1
                    self.dnfs[key] += not entry.classified
        if race.results:
            winner = race.results[0].driver
            for slot, entry in enumerate(race.qualifying):
                self.slot_starts[slot] += 1
                self.slot_wins[slot] += entry.driver == winner
            self.entries = [(e.driver, e.team) for e in race.results]

    def features(self, field, stage):
        rows = []
        for index, (driver, team) in enumerate(field):
            row = [
                self.form[kind, who, name].value()
                for kind in ("race", "quali")
                for who, name in (("driver", driver), ("team", team))
            ]
            if stage == "post":
                row += [spread(index, len(field)), -np.log(index + 1)]
            rows.append(row)
        x = np.array(rows, dtype=float)
        return x - x.mean(axis=0)

    def dnf_rates(self, field):
        overall = (self.dnfs["all"] + 2) / (self.starts["all"] + 16)
        return np.array(
            [
                (self.dnfs[d] + DNF_PRIOR * overall) / (self.starts[d] + DNF_PRIOR)
                for d, _ in field
            ]
        )

    def baseline(self, field, stage):
        """Simple rival: qualifying order, or the points order before it."""
        drivers = [d for d, _ in field]
        if stage == "post":
            return drivers
        return sorted(
            drivers,
            key=lambda d: (-self.points.get(d, 0), -self.last_points.get(d, 0), d),
        )

    def baseline_win(self, field, stage):
        """Past win rate of each qualifying slot (post stage only)."""
        if stage != "post":
            return None
        rates = np.array(
            [
                (self.slot_wins[i] + 0.1) / (self.slot_starts[i] + 2)
                for i in range(len(field))
            ]
        )
        return {d: float(p) for (d, _), p in zip(field, rates / rates.sum())}


def race_field(race, history, stage):
    if stage == "post":
        return [(e.driver, e.team) for e in race.qualifying]
    # Before qualifying the line-up is not known, so use the previous race's.
    return list(history.entries)


def training_example(race, history, stage):
    """Feature rows in finishing order, for classified drivers only."""
    field = race_field(race, history, stage)
    if not field:
        return None
    rows = dict(zip((d for d, _ in field), history.features(field, stage)))
    order = [e.driver for e in race.results if e.classified and e.driver in rows]
    return np.array([rows[d] for d in order]) if len(order) > 2 else None


def fit(examples):
    """Fit ranking weights with Newton's method (the objective is convex)."""
    size = examples[0].shape[1]
    weights = np.zeros(size)
    ages = np.arange(len(examples))[::-1]
    importance = 0.5 ** (ages / RACE_HALF_LIFE)

    def evaluate(w, derivatives=True):
        loss = 0.5 * L2 * w @ w
        grad, hess = L2 * w, L2 * np.eye(size)
        for x, scale in zip(examples, importance):
            score = x @ w
            for i in range(len(x) - 1):
                rest = x[i:]
                top = score[i:].max()
                p = np.exp(score[i:] - top)
                total = p.sum()
                loss += scale * (np.log(total) + top - score[i])
                if derivatives:
                    p /= total
                    mean = p @ rest
                    grad = grad + scale * (mean - x[i])
                    hess = hess + scale * (
                        (rest * p[:, None]).T @ rest - np.outer(mean, mean)
                    )
        return loss, grad, hess

    for _ in range(50):
        loss, grad, hess = evaluate(weights)
        step = np.linalg.solve(hess, grad)
        rate = 1.0
        while rate > 1e-6 and evaluate(weights - rate * step, False)[0] > loss:
            rate /= 2
        weights = weights - rate * step
        if np.abs(rate * step).max() < 1e-5:
            break
    return weights


def simulate(scores, dnf, seed):
    """Sample full race orders; retirements are placed behind all finishers."""
    rng = np.random.default_rng(seed)
    shape = (SIMULATIONS, len(scores))
    pace = scores + rng.gumbel(size=shape)
    pace = pace - 1000 * (rng.random(shape) < dnf)
    return (-pace).argsort(axis=1).argsort(axis=1) + 1


def predict(race, history, weights, stage):
    field = race_field(race, history, stage)
    scores = history.features(field, stage) @ weights
    dnf = history.dnf_rates(field)
    ranks = simulate(scores, dnf, race.season * 100 + race.round)
    drivers = [
        {
            "driver": driver,
            "team": team,
            "win": round(float((ranks[:, i] == 1).mean()), 5),
            "podium": round(float((ranks[:, i] <= 3).mean()), 5),
            "points": round(float((ranks[:, i] <= 10).mean()), 5),
            "dnf": round(float(dnf[i]), 5),
            "expected": round(float(ranks[:, i].mean()), 3),
        }
        for i, (driver, team) in enumerate(field)
    ]
    drivers.sort(key=lambda d: (d["expected"], d["driver"]))
    return {
        "drivers": drivers,
        "baseline": history.baseline(field, stage),
        "baseline_win": history.baseline_win(field, stage),
    }


def walk(races, stage):
    """Yield (race, history, earlier examples) in order, never looking ahead."""
    history, examples = History(), []
    for race in races:
        if not race.results:
            continue
        history.start_season(race.season)
        yield race, history, examples
        example = training_example(race, history, stage)
        if example is not None:
            examples.append(example)
        history.add(race)


def predict_next(race, races, stage):
    """Predict a race from the results of strictly earlier races."""
    history, examples = History(), []
    earlier = [r for r in races if r.key < race.key]
    for past, history, examples in walk(earlier, stage):
        pass
    # The generator has finished, so history and examples include every race.
    history.start_season(race.season)
    return predict(race, history, fit(examples), stage)
