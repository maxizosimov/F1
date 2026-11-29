"""Download race data from the Jolpica API and normalise it."""

import json
import re
import time
import unicodedata
import urllib.error
import urllib.request
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path

API = "https://api.jolpi.ca/ergast/f1"
PAGE = 100
FIRST_SEASON = 2020
REQUEST_GAP = 1.5  # seconds; keeps us under the API's rate limit


@dataclass
class Entry:
    driver: str
    team: str
    position: int
    classified: bool = True
    started: bool = True
    points: float = 0.0


@dataclass
class Race:
    season: int
    round: int
    name: str
    start: datetime
    quali_start: datetime | None = None
    qualifying: list[Entry] = field(default_factory=list)
    results: list[Entry] = field(default_factory=list)

    @property
    def key(self):
        return (self.season, self.round)

    @property
    def id(self):
        return f"{self.season}-{self.round:02d}"

    @property
    def slug(self):
        """Identity for saved files. Rounds get renumbered after a cancellation."""
        plain = unicodedata.normalize("NFKD", self.name).encode("ascii", "ignore")
        name = re.sub(r"[^a-z0-9]+", "-", plain.decode().lower()).strip("-")
        return f"{self.season}-{name}"


def parse_time(day, clock):
    # Without a published time, midnight is the safe choice: it can only make
    # a prediction deadline earlier, never later.
    text = f"{day}T{(clock or '00:00:00Z').replace('Z', '+00:00')}"
    return datetime.fromisoformat(text).astimezone(timezone.utc)


def retry_delay(attempt, retry_after=None):
    """Seconds to wait: what the server asks for, or 10, 20, 40..."""
    if retry_after and retry_after.isdigit():
        return max(int(retry_after), 1)
    return 10 * 2**attempt


def get_json(url, attempts=5):
    for attempt in range(attempts):
        retry_after = None
        try:
            request = urllib.request.Request(url, headers={"User-Agent": "f1predict"})
            with urllib.request.urlopen(request, timeout=30) as response:
                payload = json.load(response)
            time.sleep(REQUEST_GAP)
            return payload
        except urllib.error.HTTPError as error:
            if error.code != 429 and error.code < 500:
                raise
            if attempt == attempts - 1:
                raise
            retry_after = error.headers.get("Retry-After")
        except (urllib.error.URLError, TimeoutError):
            if attempt == attempts - 1:
                raise
        time.sleep(retry_delay(attempt, retry_after))


def fetch_pages(path, fetch=get_json):
    """Return every race block for a path. A race can span two pages."""
    races, offset = [], 0
    while True:
        data = fetch(f"{API}/{path}.json?limit={PAGE}&offset={offset}")["MRData"]
        races.extend(data["RaceTable"]["Races"])
        # The server may cap the page size below what we asked for.
        offset += int(data["limit"])
        if offset >= int(data["total"]):
            return races


def fetch_season(season, fetch=get_json):
    return {
        "schedule": fetch_pages(f"{season}", fetch),
        "qualifying": fetch_pages(f"{season}/qualifying", fetch),
        "results": fetch_pages(f"{season}/results", fetch),
    }


def parse_season(raw):
    races = {}
    for item in raw["schedule"]:
        quali = item.get("Qualifying")
        race = Race(
            int(item["season"]),
            int(item["round"]),
            item["raceName"],
            parse_time(item["date"], item.get("time")),
            parse_time(quali["date"], quali.get("time")) if quali else None,
        )
        races[race.round] = race
    for item in raw["qualifying"]:
        for row in item["QualifyingResults"]:
            races[int(item["round"])].qualifying.append(
                Entry(
                    row["Driver"]["driverId"],
                    row["Constructor"]["constructorId"],
                    int(row["position"]),
                )
            )
    for item in raw["results"]:
        for row in item["Results"]:
            text = row["positionText"]
            races[int(item["round"])].results.append(
                Entry(
                    row["Driver"]["driverId"],
                    row["Constructor"]["constructorId"],
                    int(row["position"]),
                    classified=text.isdigit(),
                    started=text not in {"W", "F"}
                    and row.get("status") != "Did not start",
                    points=float(row["points"]),
                )
            )
    for race in races.values():
        race.qualifying.sort(key=lambda e: e.position)
        race.results.sort(key=lambda e: e.position)
    return [races[n] for n in sorted(races)]


def load_races(cache, now, first=FIRST_SEASON, fetch=get_json):
    """Load all seasons. Past seasons come from cache; recent ones are refreshed."""
    cache = Path(cache)
    cache.mkdir(parents=True, exist_ok=True)
    races = []
    for season in range(first, now.year + 1):
        path = cache / f"{season}.json"
        # Refresh last season too through January, for late stewards' decisions.
        final = season < now.year - 1 or (season == now.year - 1 and now.month > 1)
        raw = None
        if path.exists():
            saved = json.loads(path.read_text())
            if final and saved.get("final"):
                raw = saved
        if raw is None:
            raw = fetch_season(season, fetch)
            raw["final"] = final
            path.write_text(json.dumps(raw))
        races.extend(parse_season(raw))
    return sorted(races, key=lambda r: r.key)
