import copy
import json
from datetime import datetime, timedelta, timezone

import numpy as np
import pytest

from f1predict import ledger
from f1predict.cli import update
from f1predict.data import Entry, Race, fetch_pages, parse_season, retry_delay
from f1predict.model import History, fit, predict_next, simulate, walk
from f1predict.scoring import rank_metrics, score

START = datetime(2026, 1, 4, 14, tzinfo=timezone.utc)


def make_races(count=6, size=20):
    rng = np.random.default_rng(1)
    races = []
    for n in range(count):
        start = START + timedelta(days=7 * n)
        race = Race(2026, n + 1, f"Race {n + 1}", start, start - timedelta(days=1))
        for attr in ("qualifying", "results"):
            order = np.argsort(np.arange(size) + rng.normal(0, 3, size))
            entries = [
                Entry(f"d{d}", f"t{d // 2}", i + 1, points=max(10 - i, 0))
                for i, d in enumerate(order)
            ]
            setattr(race, attr, entries)
        race.results[-1].classified = False
        races.append(race)
    return races


@pytest.fixture
def season():
    """Five finished races, and a sixth that has only been qualified for."""
    races = make_races()
    races[-1].results = []
    return races


@pytest.mark.parametrize("stage", ["pre", "post"])
def test_later_results_do_not_change_a_prediction(stage):
    races = make_races()
    before = predict_next(races[3], races, stage)
    changed = copy.deepcopy(races)
    for race in changed[3:]:
        race.results.reverse()
    for race in changed[4:] if stage == "post" else changed[3:]:
        race.qualifying.reverse()
    assert predict_next(changed[3], changed, stage) == before


@pytest.mark.parametrize("stage", ["pre", "post"])
def test_live_and_backtest_use_the_same_inputs(stage):
    races = make_races()
    for race, history, examples in walk(races, stage):
        if race is races[-1]:
            from f1predict.model import predict

            replay = predict(race, history, fit(examples), stage)
            break
    assert predict_next(races[-1], races, stage) == replay


def test_last_race_is_included_in_the_next_prediction():
    races = make_races()
    races[4].results[0].driver = "newcomer"
    names = [d["driver"] for d in predict_next(races[5], races, "pre")["drivers"]]
    assert "newcomer" in names


def test_probabilities_add_up(season):
    drivers = predict_next(season[-1], season, "post")["drivers"]
    for key, total in (("win", 1), ("podium", 3), ("points", 10)):
        assert sum(d[key] for d in drivers) == pytest.approx(total, abs=1e-3)


def test_fit_recovers_the_direction():
    rng = np.random.default_rng(0)
    examples = []
    for _ in range(60):
        x = rng.normal(size=(20, 2))
        examples.append(x[np.argsort(-(x @ [2.0, -1.0] + rng.gumbel(size=20)))])
    weights = fit(examples)
    assert weights[0] > 1.5 and -1.5 < weights[1] < -0.5


def test_retired_drivers_finish_behind_everyone():
    ranks = simulate(np.array([5.0, 0.0, 0.0]), np.array([1.0, 0.0, 0.0]), 1)
    assert (ranks[:, 0] == 3).all()


def test_new_season_fades_form_and_resets_points():
    history = History()
    races = make_races(2)
    history.add(races[0])
    winner = races[0].results[0].driver
    form = history.form["race", "driver", winner].value()
    history.start_season(2027)
    assert 0 < history.form["race", "driver", winner].value() < form
    assert winner not in history.points and history.last_points[winner] == 10


def test_post_prediction_is_saved_once(season, tmp_path):
    race = season[-1]
    now = race.start - timedelta(hours=2)
    ledger.lock(tmp_path, race, season, "post", now)
    path = ledger.prediction_path(tmp_path, race, "post")
    saved = path.read_bytes()
    race.qualifying.reverse()
    with pytest.raises(ledger.NotReady, match="already saved"):
        ledger.lock(tmp_path, race, season, "post", now)
    assert path.read_bytes() == saved


def test_nothing_is_saved_from_race_start(season, tmp_path):
    with pytest.raises(ledger.NotReady, match="race has already started"):
        ledger.lock(tmp_path, season[-1], season, "post", season[-1].start)


def test_post_waits_for_full_qualifying(season, tmp_path):
    race = season[-1]
    race.qualifying = race.qualifying[:10]
    with pytest.raises(ledger.NotReady, match="not complete"):
        ledger.lock(tmp_path, race, season, "post", race.start - timedelta(hours=2))


def test_waits_for_previous_result(season, tmp_path):
    season[-2].results = []
    now = season[-2].start + timedelta(days=1)
    with pytest.raises(ledger.NotReady, match="previous race"):
        ledger.lock(tmp_path, season[-1], season, "post", now)


def test_pre_window(season, tmp_path):
    race = season[-1]
    race.qualifying = []
    quali = race.quali_start
    with pytest.raises(ledger.NotReady, match="too early"):
        ledger.check_ready(race, season, "pre", quali - timedelta(days=3, minutes=1))
    with pytest.raises(ledger.NotReady, match="qualifying has already"):
        ledger.check_ready(race, season, "pre", quali)
    ledger.check_ready(race, season, "pre", quali - timedelta(hours=1))


def test_update_saves_then_scores_after_renumbering(season, tmp_path):
    race = season[-1]
    update(tmp_path, season, race.start - timedelta(hours=2))
    assert "Waiting for result" in (tmp_path / "REPORT.md").read_text()
    path = ledger.prediction_path(tmp_path, race, "post")
    saved = path.read_bytes()

    race.results = make_races()[-1].results
    race.round = 5
    season[-2].round = 6
    update(tmp_path, season, race.start + timedelta(hours=5))
    row = json.loads((tmp_path / "scores" / "2026-race-6-post.json").read_text())
    assert row["actual"] == [e.driver for e in race.results]
    report = (tmp_path / "REPORT.md").read_text()
    assert "Races scored: 1" in report and "Waiting for result" not in report
    assert path.read_bytes() == saved


def test_perfect_and_reversed_orders():
    names = list("abcde")
    assert rank_metrics(names, names) == {"mae": 0, "spearman": 1}
    assert rank_metrics(names[::-1], names)["spearman"] == pytest.approx(-1)


def test_surprise_winner_counts_as_a_miss():
    drivers = [
        {"driver": d, "win": w, "podium": w} for d, w in zip("abc", (0.5, 0.3, 0.2))
    ]
    prediction = {"drivers": drivers, "baseline": list("abc")}
    results = [Entry(d, "t", i + 1) for i, d in enumerate("xabc")]
    row = score(prediction, results)
    assert row["not_predicted"] == ["x"]
    assert row["model"]["winner"] == row["baseline"]["winner"] == 0


def test_paging_follows_the_server_limit():
    urls = []

    def fetch(url):
        urls.append(url)
        page = {"limit": "30", "total": "65", "RaceTable": {"Races": [len(urls)]}}
        return {"MRData": page}

    assert fetch_pages("2026/results", fetch) == [1, 2, 3]
    assert [u.split("offset=")[1] for u in urls] == ["0", "30", "60"]


def test_retry_delay_follows_the_server():
    assert retry_delay(0, "42") == 42
    assert retry_delay(2) == 40


def test_split_races_are_joined_and_non_starters_marked():
    def result(position, text, status):
        return {
            "Driver": {"driverId": f"d{position}"},
            "Constructor": {"constructorId": "t"},
            "position": str(position),
            "positionText": text,
            "status": status,
            "points": "0",
        }

    raw = {
        "schedule": [
            {"season": "2026", "round": "1", "raceName": "São Paulo Grand Prix",
             "date": "2026-11-08", "time": "17:00:00Z"}
        ],
        "qualifying": [],
        "results": [
            {"round": "1", "Results": [result(1, "1", "Finished")]},
            {"round": "1", "Results": [result(2, "R", "Retired"),
                                       result(3, "W", "Did not start")]},
        ],
    }
    (race,) = parse_season(raw)
    assert race.slug == "2026-sao-paulo-grand-prix"
    flags = [(e.classified, e.started) for e in race.results]
    assert flags == [(True, True), (False, True), (False, False)]
