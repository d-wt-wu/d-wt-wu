"""Refresh the live parts of README.md. Standard library only.

Two sources:
  1. The Know Your Commute API, for TTC bus delay totals and the monthly chart.
  2. The GitHub API, for my latest commits.

Each source updates on its own. If one is down, its last good values stay in
the README and the other source still updates.
"""

import calendar
import json
import os
import re
import sys
import time
import urllib.request
from datetime import date, datetime
from html import escape
from pathlib import Path
from zoneinfo import ZoneInfo

ROOT = Path(__file__).resolve().parent.parent
API = "https://know-your-commute.onrender.com/api/v1"
OWNER = "d-wt-wu"
REPOS = ["know-your-commute", "tracerace"]
MAX_COMMITS = 4
TORONTO = ZoneInfo("America/Toronto")

THEMES = {
    "light": {"text": "#1f2328", "muted": "#59636e", "axis": "#d1d9e0", "bar": "#d8cfc0", "latest": "#b45309"},
    "dark": {"text": "#f0f6fc", "muted": "#9198a1", "axis": "#3d444d", "bar": "#4a4640", "latest": "#c97f22"},
}


def get_json(url, headers=None, attempts=4, timeout=90):
    """The free host sleeps when idle, so allow a slow first response and retry."""
    for attempt in range(attempts):
        try:
            request = urllib.request.Request(url, headers={"User-Agent": OWNER, **(headers or {})})
            with urllib.request.urlopen(request, timeout=timeout) as response:
                return json.load(response)
        except Exception:
            if attempt == attempts - 1:
                raise
            time.sleep(10 * (attempt + 1))


def replace_block(text, name, content):
    pattern = re.compile(rf"(<!-- {name} starts -->).*?(<!-- {name} ends -->)", re.DOTALL)
    if not pattern.search(text):
        raise ValueError(f"README has no '{name}' block")
    return pattern.sub(lambda m: f"{m[1]}\n{content}\n{m[2]}", text)


def show_date(value):
    return f"{value:%b} {value.day}, {value.year}"


def toronto_date(timestamp):
    """APIs report UTC, which can be a day ahead of Toronto in the evening."""
    return datetime.fromisoformat(timestamp.replace("Z", "+00:00")).astimezone(TORONTO).date()


def monthly_totals(daily_records, last_day):
    """Sum daily counts by month, leaving out a final month that is not finished."""
    totals = {}
    for row in daily_records:
        totals[row["report_date"][:7]] = totals.get(row["report_date"][:7], 0) + row["reported_records"]
    if last_day.day != calendar.monthrange(last_day.year, last_day.month)[1]:
        totals.pop(f"{last_day:%Y-%m}", None)
    return sorted(totals.items())


def render_commute(health, summary, month):
    delays = next(r for r in health["resources"] if r["kind"] == "delays")
    start = date.fromisoformat(delays["coverage"]["start"])
    end = date.fromisoformat(delays["coverage"]["end"])
    checked = toronto_date(delays["last_successful_attempt"]["finished_at"])
    median = summary["summary"]["median_recorded_delay_minutes"]
    month_name = f"{date.fromisoformat(month + '-01'):%B %Y}"
    return "\n".join(
        [
            f"- **{delays['quality']['accepted_count']:,}** records loaded",
            f"- {show_date(start)} to {show_date(end)}",
            f"- **{median:g} min** median recorded delay, {month_name}",
            f"- Source checked {show_date(checked)}",
        ]
    )


def render_commits(commits_by_repo):
    rows = []
    for repo, commits in commits_by_repo.items():
        for item in commits:
            title = item["commit"]["message"].splitlines()[0].replace("[skip ci]", "").strip()
            is_bot = (item.get("author") or {}).get("type") == "Bot"
            if is_bot or title.startswith("Merge "):
                continue
            rows.append((item["commit"]["author"]["date"], repo, title, item["html_url"]))
    rows.sort(reverse=True)
    lines = []
    for when, repo, title, url in rows[:MAX_COMMITS]:
        title = re.sub(r"([\[\]*_`<>|])", r"\\\1", title)
        lines.append(f"[{title}]({url})<br><sub>{repo}, {show_date(toronto_date(when))}</sub>")
    return "\n\n".join(lines)


def render_chart(months, theme):
    color = THEMES[theme]
    width, height, left, right, top, base = 846, 210, 4, 4, 74, 178
    step = (width - left - right) / len(months)
    bar = min(24, step - 6)
    peak = max(count for _, count in months)
    font = "font-family=\"-apple-system,BlinkMacSystemFont,'Segoe UI','Noto Sans',Helvetica,Arial,sans-serif\""
    out = [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {width} {height}" role="img" {font}>',
        "<title>TTC bus delay records reported each month</title>",
        f'<text x="{left}" y="20" font-size="15" font-weight="600" fill="{color["text"]}">TTC bus delay records reported each month</text>',
        f'<text x="{left}" y="40" font-size="12" fill="{color["muted"]}">Counts of reports, not a reliability score. Data: City of Toronto / TTC, Open Government Licence.</text>',
    ]
    for i, (month, count) in enumerate(months):
        x = left + i * step + (step - bar) / 2
        y = base - (base - top) * count / peak
        is_latest = i == len(months) - 1
        fill = color["latest"] if is_latest else color["bar"]
        out.append(
            f'<path d="M{x:.1f} {base}V{y + 4:.1f}q0-4 4-4h{bar - 8:.1f}q4 0 4 4V{base}z" fill="{fill}">'
            f"<title>{escape(month)}: {count:,}</title></path>"
        )
        if is_latest or count == peak:
            weight, ink = ("600", color["text"]) if is_latest else ("400", color["muted"])
            out.append(
                f'<text x="{x + bar / 2:.1f}" y="{y - 7:.1f}" font-size="12" font-weight="{weight}" '
                f'text-anchor="middle" fill="{ink}">{count:,}</text>'
            )
        first = date.fromisoformat(month + "-01")
        if i == 0 or first.month in (1, 7) or is_latest:
            label = f"{first:%b %Y}" if i == 0 or first.month == 1 or is_latest else f"{first:%b}"
            anchor, label_x = ("start", x) if i == 0 else ("end", x + bar) if is_latest else ("middle", x + bar / 2)
            out.append(
                f'<text x="{label_x:.1f}" y="{base + 20}" font-size="12" text-anchor="{anchor}" fill="{color["muted"]}">{label}</text>'
            )
    out.append(f'<path d="M{left} {base + 0.5}H{width - right}" stroke="{color["axis"]}"/></svg>')
    return "\n".join(out) + "\n"


def update_commute(readme):
    health = get_json(f"{API}/data-health")
    patterns = get_json(f"{API}/patterns")
    delays = next(r for r in health["resources"] if r["kind"] == "delays")
    months = monthly_totals(patterns["daily_records"], date.fromisoformat(delays["coverage"]["end"]))
    latest = months[-1][0]
    year, month = map(int, latest.split("-"))
    last = calendar.monthrange(year, month)[1]
    summary = get_json(f"{API}/summary?start={latest}-01&end={latest}-{last}")
    readme = replace_block(readme, "commute", render_commute(health, summary, latest))
    for theme in THEMES:
        (ROOT / "assets" / f"ttc-delays-{theme}.svg").write_text(render_chart(months, theme), encoding="utf-8")
    return readme


def update_commits(readme):
    token = os.environ.get("GITHUB_TOKEN")
    headers = {"Accept": "application/vnd.github+json"}
    if token:
        headers["Authorization"] = f"Bearer {token}"
    found = {
        repo: get_json(f"https://api.github.com/repos/{OWNER}/{repo}/commits?per_page=20", headers, timeout=30)
        for repo in REPOS
    }
    return replace_block(readme, "commits", render_commits(found))


def main():
    path = ROOT / "README.md"
    readme = path.read_text(encoding="utf-8")
    failures = []
    for update in (update_commute, update_commits):
        try:
            readme = update(readme)
        except Exception as error:
            failures.append(update.__name__)
            print(f"::warning::{update.__name__} kept its old values: {error}")
    path.write_text(readme, encoding="utf-8")
    # One source being down is expected now and then. Both failing is worth a red build.
    return 1 if len(failures) == 2 else 0


if __name__ == "__main__":
    sys.exit(main())
