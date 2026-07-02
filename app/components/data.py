"""Cached data/model loaders shared by every dashboard page.

Centralizing these here means each page just calls ``load_matches()`` etc.
and gets back either a DataFrame or ``None`` (with a friendly Streamlit
warning already shown) — pages never need to know the exact file layout of
``data/processed/`` or ``models/``, and never crash the whole app when the
2026 tournament data isn't available yet.
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
import streamlit as st

ROOT_DIR = Path(__file__).resolve().parents[2]
PROCESSED_DIR = ROOT_DIR / "data" / "processed"
MODELS_DIR = ROOT_DIR / "models"

if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from scripts.utils import find_col  # noqa: E402


def _load_parquet(path: Path, friendly_name: str) -> pd.DataFrame | None:
    """Load a Parquet file, surfacing a friendly warning if it's missing.

    Args:
        path: Full path to the Parquet file.
        friendly_name: Human-readable name shown in the warning message.

    Returns:
        The loaded DataFrame, or ``None`` if the file doesn't exist or fails to load.
    """
    if not path.exists():
        st.warning(
            f"Dados de '{friendly_name}' ainda não disponíveis. "
            "Rode `python scripts/download_data.py` e `python scripts/preprocess.py`."
        )
        return None
    try:
        return pd.read_parquet(path)
    except Exception as exc:  # noqa: BLE001 - surface any read failure to the user
        st.error(f"Erro ao carregar '{friendly_name}': {exc}")
        return None


@st.cache_data(show_spinner=False)
def load_matches() -> pd.DataFrame | None:
    """Load the cleaned matches table.

    Returns:
        Matches DataFrame, or ``None`` if unavailable.
    """
    return _load_parquet(PROCESSED_DIR / "matches_clean.parquet", "partidas")


@st.cache_data(show_spinner=False)
def load_events() -> pd.DataFrame | None:
    """Load the cleaned match events table (goals, cards).

    Returns:
        Events DataFrame, or ``None`` if unavailable.
    """
    return _load_parquet(PROCESSED_DIR / "events_clean.parquet", "eventos")


@st.cache_data(show_spinner=False)
def load_players() -> pd.DataFrame | None:
    """Load the cleaned players table.

    Returns:
        Players DataFrame, or ``None`` if unavailable.
    """
    return _load_parquet(PROCESSED_DIR / "players_clean.parquet", "jogadores")


@st.cache_data(show_spinner=False)
def load_team_features() -> pd.DataFrame | None:
    """Load the per-team feature lookup table used by the predictor.

    Returns:
        DataFrame indexed by team name, or ``None`` if unavailable.
    """
    path = MODELS_DIR / "team_features.parquet"
    if not path.exists():
        st.warning(
            "Tabela de referência de seleções não encontrada. "
            "Rode `python scripts/train_model.py` primeiro."
        )
        return None
    try:
        return pd.read_parquet(path)
    except Exception as exc:  # noqa: BLE001
        st.error(f"Erro ao carregar referência de seleções: {exc}")
        return None


@st.cache_data(show_spinner=False)
def compute_team_summary(matches: pd.DataFrame, events: pd.DataFrame | None) -> pd.DataFrame:
    """Aggregate the matches table into one row per team.

    Reshapes home/away rows into a long team-per-row format and computes
    goals scored/conceded, points percentage, and goal difference — always
    real, derived purely from match scores — plus xG/possession/fair-play
    averages *when a team_stats source provides them* (``NaN`` otherwise;
    callers should check for that rather than assume they're populated).
    Powers both the overview scatter plot and the team-analysis radar chart.

    Args:
        matches: Cleaned matches table (see ``load_matches``).
        events: Cleaned events table (see ``load_events``), or ``None``.

    Returns:
        DataFrame with one row per team; empty if matches lacks the
        minimum required columns (team names + scores).
    """
    home_col = find_col(matches, ["home_team", "home", "team_home"])
    away_col = find_col(matches, ["away_team", "away", "team_away"])
    home_score_col = find_col(matches, ["home_score", "home_goals", "score_home"])
    away_score_col = find_col(matches, ["away_score", "away_goals", "score_away"])
    if not all([home_col, away_col, home_score_col, away_score_col]):
        return pd.DataFrame()

    def _paired(base_candidates: list[str]) -> tuple[str | None, str | None]:
        home_c = find_col(matches, [f"home_{c}" for c in base_candidates])
        away_c = find_col(matches, [f"away_{c}" for c in base_candidates])
        return home_c, away_c

    xg_home, xg_away = _paired(["xg_avg", "xg", "expected_goals"])
    poss_home, poss_away = _paired(["possession_avg", "possession"])
    fair_home, fair_away = _paired(["fair_play_score", "fair_play"])

    def _side_frame(
        team_c: str, gf_c: str, ga_c: str, xg_c: str | None, poss_c: str | None, fair_c: str | None
    ) -> pd.DataFrame:
        return pd.DataFrame(
            {
                "team": matches[team_c],
                "goals_for": matches[gf_c],
                "goals_against": matches[ga_c],
                "xg": matches[xg_c] if xg_c else np.nan,
                "possession": matches[poss_c] if poss_c else np.nan,
                "fair_play": matches[fair_c] if fair_c else np.nan,
            }
        )

    long_df = pd.concat(
        [
            _side_frame(home_col, home_score_col, away_score_col, xg_home, poss_home, fair_home),
            _side_frame(away_col, away_score_col, home_score_col, xg_away, poss_away, fair_away),
        ],
        ignore_index=True,
    )

    long_df["points"] = np.select(
        [long_df["goals_for"] > long_df["goals_against"], long_df["goals_for"] == long_df["goals_against"]],
        [3, 1],
        default=0,
    )

    summary = long_df.groupby("team").agg(
        matches_played=("goals_for", "count"),
        avg_goals_scored=("goals_for", "mean"),
        avg_goals_conceded=("goals_against", "mean"),
        xg_avg=("xg", "mean"),
        possession_avg=("possession", "mean"),
        fair_play_score=("fair_play", "mean"),
        points=("points", "sum"),
    )
    # Real, always-available (not dependent on any external stats source):
    summary["points_pct"] = summary["points"] / (summary["matches_played"] * 3) * 100
    summary["goal_diff_avg"] = summary["avg_goals_scored"] - summary["avg_goals_conceded"]

    summary["cards_total"] = 0.0
    if events is not None:
        team_col = find_col(events, ["team", "team_name"])
        type_col = find_col(events, ["event_type", "type"])
        if team_col and type_col:
            cards = events[events[type_col].astype(str).str.contains("card", case=False, na=False)]
            card_counts = cards.groupby(team_col).size()
            summary["cards_total"] = card_counts.reindex(summary.index).fillna(0)

    return summary.reset_index()


@st.cache_resource(show_spinner=False)
def load_model() -> dict[str, Any] | None:
    """Load the serialized predictor bundle (model + metadata).

    Returns:
        Dict with keys ``model``, ``model_type``, ``feature_names``,
        ``class_labels``, or ``None`` if no model has been trained yet.
    """
    path = MODELS_DIR / "predictor.joblib"
    if not path.exists():
        st.warning(
            "Modelo preditivo ainda não treinado. Rode `python scripts/train_model.py` primeiro."
        )
        return None
    try:
        return joblib.load(path)
    except Exception as exc:  # noqa: BLE001
        st.error(f"Erro ao carregar o modelo: {exc}")
        return None


def build_matchup_features(
    team1: str,
    team2: str,
    is_knockout: bool,
    feature_names: list[str],
    team_features: pd.DataFrame,
) -> pd.DataFrame | None:
    """Assemble a single-row feature DataFrame for a hypothetical team1-vs-team2 matchup.

    Shared by the Preditor page (user-chosen matchup) and the Visão Geral
    knockout-stage simulator (matchups determined by real results so far).

    Args:
        team1: Home/first team name.
        team2: Away/second team name.
        is_knockout: Whether this is a knockout-stage match.
        feature_names: Ordered feature columns expected by the model.
        team_features: Per-team reference table (see ``load_team_features``).

    Returns:
        A one-row DataFrame ordered like ``feature_names``, or ``None`` if
        either team is missing from the reference table.
    """
    if team1 not in team_features.index or team2 not in team_features.index:
        return None
    t1_row = team_features.loc[team1]
    t2_row = team_features.loc[team2]
    row = {
        "home_ranking": t1_row.get("ranking", np.nan),
        "away_ranking": t2_row.get("ranking", np.nan),
        "home_form": t1_row.get("form", np.nan),
        "away_form": t2_row.get("form", np.nan),
        "home_avg_goals_scored": t1_row.get("avg_goals_scored", np.nan),
        "away_avg_goals_scored": t2_row.get("avg_goals_scored", np.nan),
        "home_avg_goals_conceded": t1_row.get("avg_goals_conceded", np.nan),
        "away_avg_goals_conceded": t2_row.get("avg_goals_conceded", np.nan),
        "home_xg_avg": t1_row.get("xg_avg", np.nan),
        "away_xg_avg": t2_row.get("xg_avg", np.nan),
        "ranking_diff": t1_row.get("ranking", np.nan) - t2_row.get("ranking", np.nan),
        "is_knockout": int(is_knockout),
    }
    return pd.DataFrame([row])[feature_names].fillna(0.0)
