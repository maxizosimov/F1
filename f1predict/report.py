"""Write the Markdown report."""

from .scoring import summarise

STAGE_NAMES = {"pre": "Before qualifying", "post": "After qualifying"}
BASELINE_NAMES = {"pre": "Points order", "post": "Qualifying order"}
METRICS = (
    ("winner", "Winner correct", "{:.0%}"),
    ("podium", "Podium drivers correct (of 3)", "{:.2f}"),
    ("mae", "Average places off (lower is better)", "{:.2f}"),
    ("spearman", "Order match (1 is perfect)", "{:.3f}"),
    ("winner_log_loss", "Winner probability error (lower is better)", "{:.3f}"),
)


def summary_table(summary, stage):
    lines = [f"| | Model | {BASELINE_NAMES[stage]} |", "|---|---:|---:|"]
    for key, label, style in METRICS:
        cells = [
            "n/a" if summary[who][key] is None else style.format(summary[who][key])
            for who in ("model", "baseline")
        ]
        lines.append(f"| {label} | {cells[0]} | {cells[1]} |")
    return lines


def build_report(predictions, scores):
    lines = [
        "# F1 prediction report",
        "",
        "Only predictions saved before the race are counted here.",
    ]
    done = {(s["season"], s["race"], s["stage"]) for s in scores}
    for stage, title in STAGE_NAMES.items():
        rows = [s for s in scores if s["stage"] == stage]
        lines += ["", f"## {title}", ""]
        if not rows:
            lines.append("No scored races yet.")
            continue
        lines += [f"Races scored: {len(rows)}", ""]
        lines += summary_table(summarise(rows), stage)
        lines += [
            "",
            "| Race | Winner | Model correct | Podium | Places off |",
            "|---|---|---|---:|---:|",
        ]
        for s in reversed(rows):
            model = s["model"]
            lines.append(
                f"| {s['season']} {s['race']} | {s['actual'][0]} "
                f"| {'yes' if model['winner'] else 'no'} "
                f"| {model['podium']}/3 | {model['mae']:.2f} |"
            )
    waiting = [
        p for p in predictions if (p["season"], p["race"], p["stage"]) not in done
    ]
    for p in waiting:
        lines += [
            "",
            f"## Waiting for result: {p['season']} {p['race']} "
            f"({STAGE_NAMES[p['stage']].lower()})",
            "",
            f"Saved {p['saved_at']}; race starts {p['race_start']}.",
            "",
            "| # | Driver | Win | Podium | Points | Retire |",
            "|---:|---|---:|---:|---:|---:|",
        ]
        for i, d in enumerate(p["drivers"], 1):
            lines.append(
                f"| {i} | {d['driver']} | {d['win']:.1%} | {d['podium']:.1%} "
                f"| {d['points']:.1%} | {d['dnf']:.1%} |"
            )
    return "\n".join(lines) + "\n"
