"""Shared helpers for data loading and cleaning across scripts."""

from __future__ import annotations

import pandas as pd

# Canonical team name -> known aliases seen across datasets/tournaments.
TEAM_ALIASES: dict[str, str] = {
    "usa": "United States",
    "united states of america": "United States",
    "us": "United States",
    "korea republic": "South Korea",
    "republic of korea": "South Korea",
    "korea, south": "South Korea",
    "ivory coast": "Côte d'Ivoire",
    "cote d'ivoire": "Côte d'Ivoire",
    "iran, islamic republic of": "Iran",
    "russian federation": "Russia",
    "czech republic": "Czechia",
}


def normalize_team_name(name: object) -> str | None:
    """Map a raw team name string to a canonical spelling.

    Args:
        name: Raw team name, possibly with inconsistent casing/spelling.

    Returns:
        The canonical team name, or ``None`` if the input was missing.
    """
    if name is None or (isinstance(name, float) and pd.isna(name)):
        return None
    text = str(name).strip()
    key = text.lower()
    return TEAM_ALIASES.get(key, text.title() if text.isupper() else text)


def find_col(df: pd.DataFrame, candidates: list[str]) -> str | None:
    """Find the first column in ``df`` matching any of ``candidates`` (case-insensitive).

    Args:
        df: DataFrame to search.
        candidates: Ordered list of likely column names.

    Returns:
        The actual column name in ``df``, or ``None`` if none matched.
    """
    lower_map = {c.lower(): c for c in df.columns}
    for candidate in candidates:
        if candidate.lower() in lower_map:
            return lower_map[candidate.lower()]
    return None


def fill_missing(df: pd.DataFrame, exclude: list[str] | None = None) -> pd.DataFrame:
    """Fill missing values: median for numeric columns, mode for categorical.

    Args:
        df: Source DataFrame (not mutated).
        exclude: Column names to leave untouched — e.g. score columns for
            matches that haven't been played yet, where a blank means
            "unknown" and must not be replaced with a fabricated median.

    Returns:
        A new DataFrame with nulls imputed (except in ``exclude`` columns).
    """
    df = df.copy()
    exclude = set(exclude or [])
    for col in df.columns:
        if col in exclude:
            continue
        if df[col].isna().sum() == 0:
            continue
        if pd.api.types.is_numeric_dtype(df[col]):
            df[col] = df[col].fillna(df[col].median())
        else:
            mode = df[col].mode(dropna=True)
            df[col] = df[col].fillna(mode.iloc[0] if not mode.empty else "Unknown")
    return df
