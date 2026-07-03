"""One-command refresh of the live FIFA World Cup 2026 data from Wikipedia.

Scrapes the current tournament state — group-stage and knockout matches
(with scores, venues and goal events) plus the goalscorers table — straight
from Wikipedia's structured wikitext (the same source used to seed the
project) and overwrites the CSVs under ``data/raw/fifa_world_cup_2026/``.
By default it then re-runs the preprocessing step so the dashboard picks up
the new data immediately.

This needs no Kaggle credentials — it only makes anonymous requests to the
public MediaWiki API — so it's the easy "keep the dashboard fresh" button:

    python scripts/update_data.py                 # scrape + preprocess
    python scripts/update_data.py --retrain       # also retrain the model
    python scripts/update_data.py --no-preprocess # only rewrite raw CSVs

Nothing is fabricated: matches without a played result are written with
blank scores, and a stat is omitted rather than guessed when Wikipedia
doesn't publish it.
"""

from __future__ import annotations

import argparse
import re
import subprocess
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path

import pandas as pd

_last_request_time = 0.0
_MIN_REQUEST_INTERVAL = 2.5  # seconds between API calls, to stay a polite client

ROOT_DIR = Path(__file__).resolve().parent.parent
RAW_LIVE_DIR = ROOT_DIR / "data" / "raw" / "fifa_world_cup_2026"

WIKI_API = "https://en.wikipedia.org/w/api.php"

# FIFA three-letter codes -> the exact English team names already used across
# the project (so scraped data stays consistent with the historical dataset
# and the flag lookup). Only the 48 qualified teams appear in 2026; anything
# unmapped falls back to the raw code with a warning.
FIFA_CODES: dict[str, str] = {
    "ALG": "Algeria", "ARG": "Argentina", "AUS": "Australia", "AUT": "Austria",
    "BEL": "Belgium", "BIH": "Bosnia and Herzegovina", "BRA": "Brazil",
    "CAN": "Canada", "CPV": "Cape Verde", "COL": "Colombia", "CRO": "Croatia",
    "CUW": "Curacao", "CZE": "Czech Republic", "COD": "DR Congo", "ECU": "Ecuador",
    "EGY": "Egypt", "ENG": "England", "FRA": "France", "GER": "Germany",
    "GHA": "Ghana", "HAI": "Haiti", "IRN": "Iran", "IRQ": "Iraq",
    "CIV": "Ivory Coast", "JPN": "Japan", "JOR": "Jordan", "MEX": "Mexico",
    "MAR": "Morocco", "NED": "Netherlands", "NZL": "New Zealand", "NOR": "Norway",
    "PAN": "Panama", "PAR": "Paraguay", "POR": "Portugal", "QAT": "Qatar",
    "KSA": "Saudi Arabia", "SCO": "Scotland", "SEN": "Senegal", "RSA": "South Africa",
    "KOR": "South Korea", "ESP": "Spain", "SWE": "Sweden", "SUI": "Switzerland",
    "TUN": "Tunisia", "TUR": "Turkey", "USA": "United States", "URU": "Uruguay",
    "UZB": "Uzbekistan",
}

GROUP_LETTERS = list("ABCDEFGHIJKL")

# Section order within the knockout-stage article -> canonical FIFA match
# number (fixed schedule; verified from the article's score-link fields).
_KO_SECTION_TO_MATCH: dict[str, int] = {
    "R16-1": 90, "R16-2": 89, "R16-3": 91, "R16-4": 92,
    "R16-5": 93, "R16-6": 94, "R16-7": 95, "R16-8": 96,
    "QF1": 97, "QF2": 98, "QF3": 99, "QF4": 100,
    "SF1": 101, "SF2": 102, "3rd": 103,
}
_KO_MATCH_ROUND: dict[int, str] = {
    **{n: "Round of 16" for n in range(89, 97)},
    **{n: "Quarter-final" for n in range(97, 101)},
    101: "Semi-final",
    102: "Semi-final",
    103: "Third place",
    104: "Final",
}


def fetch_wikitext(page: str, section: int | None = None) -> str:
    """Fetch the raw wikitext of a Wikipedia page (or one section) via the API.

    Args:
        page: Article title, e.g. ``"2026 FIFA World Cup round of 32"``.
        section: Optional section index to fetch just that section.

    Returns:
        The page's wikitext.

    Raises:
        RuntimeError: If the API reports the page is missing or errors out.
    """
    params = {
        "action": "parse",
        "page": page,
        "prop": "wikitext",
        "format": "json",
        "formatversion": "2",
    }
    if section is not None:
        params["section"] = str(section)
    url = f"{WIKI_API}?{urllib.parse.urlencode(params)}"
    req = urllib.request.Request(
        url, headers={"User-Agent": "WC26-dashboard/1.0 (portfolio project; data refresh script)"}
    )

    global _last_request_time
    import json

    for attempt in range(5):
        # Throttle: keep at least _MIN_REQUEST_INTERVAL between calls.
        wait = _MIN_REQUEST_INTERVAL - (time.monotonic() - _last_request_time)
        if wait > 0:
            time.sleep(wait)
        try:
            with urllib.request.urlopen(req, timeout=30) as resp:
                payload = json.loads(resp.read().decode("utf-8"))
            _last_request_time = time.monotonic()
            break
        except urllib.error.HTTPError as exc:
            _last_request_time = time.monotonic()
            if exc.code == 429 and attempt < 4:
                backoff = 2 ** (attempt + 1)
                print(f"  (rate limited, retrying in {backoff}s...)", file=sys.stderr)
                time.sleep(backoff)
                continue
            raise
    else:  # pragma: no cover - loop always breaks or raises
        raise RuntimeError(f"Gave up fetching '{page}' after repeated rate limits.")

    if "error" in payload:
        raise RuntimeError(f"Wikipedia API error for '{page}': {payload['error'].get('info')}")
    return payload["parse"]["wikitext"]


def _code_to_name(code: str) -> str:
    """Translate a FIFA trigram to a team name, falling back to the raw code.

    Args:
        code: Three-letter code such as ``"BRA"``.

    Returns:
        The mapped team name, or the code itself (with a warning) if unknown.
    """
    name = FIFA_CODES.get(code.upper())
    if name is None:
        print(f"  ! unknown FIFA code '{code}' — keeping as-is", file=sys.stderr)
        return code
    return name


def _parse_goals(block: str) -> list[tuple[str, int]]:
    """Parse a ``goals1``/``goals2`` wikitext block into (player, minute) pairs.

    Args:
        block: The wikitext between a ``|goalsN=`` field and the next field.

    Returns:
        List of ``(player_name, minute)`` tuples. Stoppage-time goals like
        ``90+2`` collapse to the base minute (90).
    """
    goals: list[tuple[str, int]] = []
    for line in block.splitlines():
        line = line.strip().lstrip("*").strip()
        # Every scorer line carries a [[player]] link; the goals block is
        # already isolated by the caller, so a leading "*" bullet is optional.
        name_match = re.search(r"\[\[([^\]|]+)(?:\|([^\]]+))?\]\]", line)
        if not name_match:
            continue
        player = (name_match.group(2) or name_match.group(1)).strip()

        # Minutes appear in three interchangeable Wikipedia styles, sometimes
        # several per scorer: {{goal|31|83}}, "45'"/"45+2'", or bare "29, 45+3".
        # Grabbing every base minute number after the player's name covers all
        # three (a "+2" stoppage suffix collapses to its base minute; "og"/"pen"
        # flags carry no digit and are ignored).
        tail = line[name_match.end():]
        for minute_match in re.finditer(r"(\d{1,3})(?:\+\d+)?", tail):
            goals.append((player, int(minute_match.group(1))))
    return goals


def _extract_football_boxes(wikitext: str) -> list[str]:
    """Return every football box's wikitext (brace-balanced), in document order.

    Independent of ``<section>`` tags, which Wikipedia applies inconsistently
    (some quoted, some not, some matches not tagged at all).

    Args:
        wikitext: Article wikitext.

    Returns:
        List of football-box wikitext strings (from ``{{#invoke:...`` to its
        matching ``}}``).
    """
    boxes: list[str] = []
    for match in re.finditer(r"\{\{#invoke:[Ff]ootball box\|main", wikitext):
        depth = 0
        i = match.start()
        while i < len(wikitext):
            if wikitext[i : i + 2] == "{{":
                depth += 1
                i += 2
            elif wikitext[i : i + 2] == "}}":
                depth -= 1
                i += 2
                if depth == 0:
                    boxes.append(wikitext[match.start() : i])
                    break
            else:
                i += 1
    return boxes


def _iter_football_boxes(wikitext: str, section_prefix: str) -> list[tuple[str, str]]:
    """Yield ``(section_id, box_text)`` for each section-tagged football box.

    Tolerates both quoted (``<section begin="A1"/>``) and unquoted
    (``<section begin=A1 />``) tag styles.

    Args:
        wikitext: Article wikitext.
        section_prefix: Section id prefix to match, e.g. ``"R16-"``.

    Returns:
        List of ``(section_id, football_box_wikitext)`` in document order.
    """
    boxes: list[tuple[str, str]] = []
    pattern = re.compile(
        r'<section begin="?(' + re.escape(section_prefix) + r'[^"/\s]*)"?\s*/>(.*?)<section end="?\1"?\s*/>',
        re.S,
    )
    for match in pattern.finditer(wikitext):
        boxes.append((match.group(1), match.group(2)))
    return boxes


def _field(box: str, name: str) -> str:
    """Extract a single ``|name=value`` field from a football box.

    Args:
        box: Football box wikitext.
        name: Field name (e.g. ``"date"``, ``"score"``, ``"goals1"``).

    Returns:
        The field's raw value (up to the next ``|field=`` or end), or "".
    """
    match = re.search(r"\|\s*" + re.escape(name) + r"\s*=(.*?)(?=\n\|[a-zA-Z0-9]+\s*=|\n\}\})", box, re.S)
    return match.group(1).strip() if match else ""


def _parse_box(box: str) -> dict | None:
    """Parse one football box into a structured match dict.

    Args:
        box: Football box wikitext (the part between section tags).

    Returns:
        Dict with date/teams/score/venue/goals, or ``None`` if it can't be
        parsed (e.g. both teams are still "Winner Match N" placeholders).
    """
    date_match = re.search(r"\{\{Start date\|(\d+)\|(\d+)\|(\d+)", box)
    date = (
        f"{int(date_match.group(1)):04d}-{int(date_match.group(2)):02d}-{int(date_match.group(3)):02d}"
        if date_match
        else ""
    )

    team_codes = re.findall(r"\{\{#invoke:flag\|fb(?:-rt)?\|([A-Z]{3})\}\}", box)
    if len(team_codes) < 2:
        return None  # placeholder slot (Winner Match N) — skip until decided
    home, away = _code_to_name(team_codes[0]), _code_to_name(team_codes[1])

    # score field looks like {{score link|ANCHOR|0–4|optional title}} — the
    # score is always the *second* pipe-arg (an unplayed match has "Match 90"
    # there instead, which simply yields no digits and stays blank).
    score_field = _field(box, "score")
    score_arg = re.search(r"score link\|[^|]*\|([^|}]*)", score_field)
    home_score: int | str = ""
    away_score: int | str = ""
    if score_arg:
        goals_match = re.search(r"(\d+)\s*[–-]\s*(\d+)", score_arg.group(1))
        if goals_match:
            home_score, away_score = int(goals_match.group(1)), int(goals_match.group(2))

    stadium_field = _field(box, "stadium")
    venues = re.findall(r"\[\[([^\]|]+)(?:\|[^\]]+)?\]\]", stadium_field)
    stadium = venues[0] if venues else ""
    city = venues[1].split(",")[0] if len(venues) > 1 else ""

    return {
        "date": date,
        "home_team": home,
        "away_team": away,
        "home_score": home_score,
        "away_score": away_score,
        "stadium": stadium,
        "city": city,
        "goals_home": _parse_goals(_field(box, "goals1")),
        "goals_away": _parse_goals(_field(box, "goals2")),
    }


def scrape_group_stage() -> list[dict]:
    """Scrape all 12 group articles into match dicts (round ``"Group Stage"``).

    Returns:
        List of match dicts, each additionally carrying ``round`` and ``group``.
    """
    matches: list[dict] = []
    for letter in GROUP_LETTERS:
        print(f"  Group {letter}...")
        try:
            wt = fetch_wikitext(f"2026 FIFA World Cup Group {letter}")
        except RuntimeError as exc:
            print(f"  ! skipping Group {letter}: {exc}", file=sys.stderr)
            continue
        # Group matches are the only football boxes on a group article, so
        # take them all directly (section tags here are unreliable).
        for box in _extract_football_boxes(wt):
            parsed = _parse_box(box)
            if parsed is None:
                continue
            parsed["round"] = "Group Stage"
            parsed["group"] = letter
            matches.append(parsed)
    return matches


def scrape_round_of_32() -> list[dict]:
    """Scrape the Round of 32 article (section ``R32-N`` -> match ``72+N``).

    Returns:
        List of match dicts with ``round == "Round of 32"`` and a ``match_id``.
    """
    print("  Round of 32...")
    matches: list[dict] = []
    try:
        wt = fetch_wikitext("2026 FIFA World Cup round of 32")
    except RuntimeError as exc:
        print(f"  ! skipping Round of 32: {exc}", file=sys.stderr)
        return matches
    for section_id, box in _iter_football_boxes(wt, "R32-"):
        parsed = _parse_box(box)
        if parsed is None:
            continue
        n = int(section_id.split("-")[1])
        parsed["round"] = "Round of 32"
        parsed["group"] = ""
        parsed["match_id"] = 72 + n
        matches.append(parsed)
    return matches


def scrape_knockout() -> list[dict]:
    """Scrape R16 → 3rd-place from the knockout article, plus the Final.

    Returns:
        List of match dicts with canonical FIFA ``match_id``s (89-104) and the
        matching ``round`` label. Undecided ties (both teams still TBD) are skipped.
    """
    print("  Round of 16 → Final...")
    matches: list[dict] = []
    try:
        wt = fetch_wikitext("2026 FIFA World Cup knockout stage")
    except RuntimeError as exc:
        print(f"  ! skipping knockout stage: {exc}", file=sys.stderr)
        return matches

    for section_id, match_num in _KO_SECTION_TO_MATCH.items():
        boxes = _iter_football_boxes(wt, section_id)
        if not boxes:
            continue
        parsed = _parse_box(boxes[0][1])
        if parsed is None:
            continue
        parsed["round"] = _KO_MATCH_ROUND[match_num]
        parsed["group"] = ""
        parsed["match_id"] = match_num
        matches.append(parsed)

    # The Final lives in its own article, transcluded into the knockout page.
    try:
        final_wt = fetch_wikitext("2026 FIFA World Cup final")
        final_boxes = _iter_football_boxes(final_wt, "Final")
        if final_boxes:
            parsed = _parse_box(final_boxes[0][1])
            if parsed is not None:
                parsed["round"] = "Final"
                parsed["group"] = ""
                parsed["match_id"] = 104
                matches.append(parsed)
    except RuntimeError as exc:
        print(f"  ! Final not available yet: {exc}", file=sys.stderr)

    return matches


def scrape_goalscorers() -> pd.DataFrame:
    """Scrape the goalscorers module data page into a players table.

    Returns:
        DataFrame with ``player,team,goals`` columns (empty if unavailable).
    """
    print("  Goalscorers...")
    try:
        wt = fetch_wikitext("Module:Goalscorers/data/2026 FIFA World Cup")
    except RuntimeError as exc:
        print(f"  ! goalscorers unavailable: {exc}", file=sys.stderr)
        return pd.DataFrame(columns=["player", "team", "goals"])

    rows = []
    for match in re.finditer(r'\{\s*"\[\[([^\]|]+)(?:\|[^\]]+)?\]\]"\s*,\s*"([A-Z]{3})"\s*,\s*(\d+)', wt):
        rows.append(
            {"player": match.group(1).strip(), "team": _code_to_name(match.group(2)), "goals": int(match.group(3))}
        )
    return pd.DataFrame(rows).sort_values("goals", ascending=False).reset_index(drop=True)


def assemble_matches(group: list[dict], r32: list[dict], ko: list[dict]) -> pd.DataFrame:
    """Combine all match sources, assigning group-stage match ids by date order.

    Args:
        group: Group-stage match dicts.
        r32: Round-of-32 match dicts (already carry ``match_id``).
        ko: Knockout match dicts R16+ (already carry ``match_id``).

    Returns:
        A tidy matches DataFrame with the project's canonical column order.
    """
    group_sorted = sorted(group, key=lambda m: (m["date"], m["home_team"]))
    for i, m in enumerate(group_sorted, start=1):
        m["match_id"] = i

    all_matches = group_sorted + r32 + ko
    columns = ["match_id", "date", "home_team", "away_team", "home_score", "away_score", "round", "group", "stadium", "city"]
    return pd.DataFrame([{c: m.get(c, "") for c in columns} for m in all_matches])


def assemble_events(matches: list[dict]) -> pd.DataFrame:
    """Flatten each match's goal list into one event row per goal.

    Args:
        matches: All match dicts (with ``goals_home``/``goals_away`` populated).

    Returns:
        DataFrame with ``match_id,team,player,minute,event_type`` (Goals only —
        Wikipedia's 2026 boxes don't record cards in a structured way).
    """
    rows = []
    for m in matches:
        for player, minute in m.get("goals_home", []):
            rows.append({"match_id": m["match_id"], "team": m["home_team"], "player": player, "minute": minute, "event_type": "Goal"})
        for player, minute in m.get("goals_away", []):
            rows.append({"match_id": m["match_id"], "team": m["away_team"], "player": player, "minute": minute, "event_type": "Goal"})
    return pd.DataFrame(rows, columns=["match_id", "team", "player", "minute", "event_type"])


def main() -> None:
    """Scrape the latest 2026 data, write the CSVs, and refresh downstream artifacts."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--no-preprocess", action="store_true", help="Only rewrite raw CSVs; skip preprocessing")
    parser.add_argument("--retrain", action="store_true", help="Also retrain the model after preprocessing")
    args = parser.parse_args()

    RAW_LIVE_DIR.mkdir(parents=True, exist_ok=True)

    print("Scraping FIFA World Cup 2026 data from Wikipedia...")
    group = scrape_group_stage()
    r32 = scrape_round_of_32()
    ko = scrape_knockout()

    if not group and not r32 and not ko:
        sys.exit("No match data could be scraped — aborting so existing CSVs aren't wiped.")

    matches_df = assemble_matches(group, r32, ko)
    all_dicts = matches_df.to_dict("records")
    # re-attach goal lists by match_id for the events table
    goals_by_id = {m["match_id"]: m for m in (group + r32 + ko)}
    for row in all_dicts:
        row.update(
            {
                "goals_home": goals_by_id.get(row["match_id"], {}).get("goals_home", []),
                "goals_away": goals_by_id.get(row["match_id"], {}).get("goals_away", []),
            }
        )
    events_df = assemble_events(all_dicts)
    players_df = scrape_goalscorers()

    matches_df.to_csv(RAW_LIVE_DIR / "matches.csv", index=False)
    events_df.to_csv(RAW_LIVE_DIR / "events.csv", index=False)
    players_df.to_csv(RAW_LIVE_DIR / "players.csv", index=False)

    played = matches_df[matches_df["home_score"] != ""]
    print(
        f"\nWrote {len(matches_df)} matches ({len(played)} played), "
        f"{len(events_df)} goal events, {len(players_df)} goalscorers."
    )

    if not args.no_preprocess:
        print("\nRunning preprocess...")
        subprocess.run([sys.executable, "-m", "scripts.preprocess"], cwd=ROOT_DIR, check=True)
    if args.retrain:
        print("\nRetraining model (this can take a few minutes)...")
        subprocess.run([sys.executable, "-m", "scripts.train_model", "--trials", "100"], cwd=ROOT_DIR, check=True)

    print("\nDone. Refresh the Streamlit app to see the latest data.")


if __name__ == "__main__":
    main()
