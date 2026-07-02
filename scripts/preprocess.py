"""Clean and merge the live FIFA World Cup 2026 relational dataset.

Reads the raw CSVs downloaded by ``download_data.py`` into
``data/raw/fifa_world_cup_2026/`` (matches, team_stats, events, players — the
exact filenames/columns of the Kaggle dataset can drift, so lookups are done
case-insensitively against a list of likely candidates), merges them into
tidy tables, and writes cleaned Parquet files to ``data/processed/``.

Usage:
    python scripts/preprocess.py
"""

from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd

from scripts.utils import fill_missing, find_col, normalize_team_name

ROOT_DIR = Path(__file__).resolve().parent.parent
RAW_DIR = ROOT_DIR / "data" / "raw" / "fifa_world_cup_2026"
PROCESSED_DIR = ROOT_DIR / "data" / "processed"


def _read_first_csv(patterns: list[str]) -> pd.DataFrame | None:
    """Read the first CSV in ``RAW_DIR`` (recursively) whose name matches a pattern.

    Args:
        patterns: Glob patterns to try, in order, e.g. ``["*match*.csv"]``.

    Returns:
        The loaded DataFrame, or ``None`` if no matching file was found.
    """
    for pattern in patterns:
        matches = sorted(RAW_DIR.rglob(pattern))
        if matches:
            return pd.read_csv(matches[0])
    return None


def load_matches() -> pd.DataFrame | None:
    """Load and lightly clean the raw matches table.

    Returns:
        Matches DataFrame with normalized team names, or ``None`` if not found.
    """
    df = _read_first_csv(["*match*.csv"])
    if df is None:
        return None

    home_col = find_col(df, ["home_team", "home", "team_home"])
    away_col = find_col(df, ["away_team", "away", "team_away"])
    if home_col:
        df[home_col] = df[home_col].map(normalize_team_name)
    if away_col:
        df[away_col] = df[away_col].map(normalize_team_name)
    return df


def load_team_stats() -> pd.DataFrame | None:
    """Load and lightly clean the raw team_stats table.

    Returns:
        Team stats DataFrame with normalized team names, or ``None`` if not found.
    """
    df = _read_first_csv(["*team_stat*.csv", "*team*.csv"])
    if df is None:
        return None
    team_col = find_col(df, ["team", "team_name", "country"])
    if team_col:
        df[team_col] = df[team_col].map(normalize_team_name)
    return df


def load_events() -> pd.DataFrame | None:
    """Load the raw events table (goals, cards, substitutions).

    Returns:
        Events DataFrame, or ``None`` if not found.
    """
    return _read_first_csv(["*event*.csv"])


def load_players() -> pd.DataFrame | None:
    """Load the raw players table.

    Returns:
        Players DataFrame with normalized team names, or ``None`` if not found.
    """
    df = _read_first_csv(["*player*.csv"])
    if df is None:
        return None
    team_col = find_col(df, ["team", "team_name", "country"])
    if team_col:
        df[team_col] = df[team_col].map(normalize_team_name)
    return df


def build_matches_clean(matches: pd.DataFrame, team_stats: pd.DataFrame | None) -> pd.DataFrame:
    """Merge matches with home/away team-level stats.

    Args:
        matches: Raw matches table.
        team_stats: Raw team_stats table, or ``None`` if unavailable.

    Returns:
        Matches enriched with ``home_*`` / ``away_*`` prefixed stat columns.
    """
    matches = matches.copy()
    # Blank score/group/round/venue means "not applicable or not known yet"
    # (future fixtures have no score; knockout matches have no group letter) —
    # never let mode/median-imputation fabricate a value for these.
    no_impute_cols = [
        c
        for c in (
            find_col(matches, ["home_score", "home_goals", "score_home"]),
            find_col(matches, ["away_score", "away_goals", "score_away"]),
            find_col(matches, ["group", "grupo"]),
            find_col(matches, ["round", "stage", "phase"]),
            find_col(matches, ["stadium", "venue"]),
            find_col(matches, ["city"]),
        )
        if c
    ]

    if team_stats is None:
        return fill_missing(matches, exclude=no_impute_cols)

    home_col = find_col(matches, ["home_team", "home", "team_home"])
    away_col = find_col(matches, ["away_team", "away", "team_away"])
    team_col = find_col(team_stats, ["team", "team_name", "country"])
    if not (home_col and away_col and team_col):
        return fill_missing(matches, exclude=no_impute_cols)

    stat_cols = [c for c in team_stats.columns if c != team_col]
    home_stats = team_stats.rename(
        columns={team_col: home_col, **{c: f"home_{c}" for c in stat_cols}}
    )
    away_stats = team_stats.rename(
        columns={team_col: away_col, **{c: f"away_{c}" for c in stat_cols}}
    )

    merged = matches.merge(home_stats, on=home_col, how="left").merge(
        away_stats, on=away_col, how="left"
    )
    return fill_missing(merged, exclude=no_impute_cols)


def main() -> None:
    """Run the full preprocessing pipeline and write Parquet outputs."""
    if not RAW_DIR.exists():
        sys.exit(
            f"Raw data directory not found: {RAW_DIR}\n"
            "Run `python scripts/download_data.py` first."
        )

    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)

    matches = load_matches()
    if matches is None:
        sys.exit(f"No matches CSV found under {RAW_DIR}.")

    team_stats = load_team_stats()
    events = load_events()
    players = load_players()

    matches_clean = build_matches_clean(matches, team_stats)
    matches_clean.to_parquet(PROCESSED_DIR / "matches_clean.parquet", index=False)
    print(f"Saved {len(matches_clean)} rows -> {PROCESSED_DIR / 'matches_clean.parquet'}")

    if events is not None:
        events_clean = fill_missing(events)
        events_clean.to_parquet(PROCESSED_DIR / "events_clean.parquet", index=False)
        print(f"Saved {len(events_clean)} rows -> {PROCESSED_DIR / 'events_clean.parquet'}")

    if players is not None:
        players_clean = fill_missing(players)
        players_clean.to_parquet(PROCESSED_DIR / "players_clean.parquet", index=False)
        print(f"Saved {len(players_clean)} rows -> {PROCESSED_DIR / 'players_clean.parquet'}")


if __name__ == "__main__":
    main()
