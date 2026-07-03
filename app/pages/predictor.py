"""Preditor — simulate a matchup with a friendly, visual, mobile-first result."""

from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd
import streamlit as st

ROOT_DIR = Path(__file__).resolve().parents[2]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from app.components.data import build_matchup_features, load_model, load_team_features
from app.components.style import collapse_html, flag_img, hero_header, section_title, team_label

_TEAM1_COLOR = "#E7C24A"
_TEAM2_COLOR = "#3987e5"
_DRAW_COLOR = "#7e9b89"

hero_header(
    "🔮 Preditor de Resultados",
    "Escolha duas seleções e veja quem o modelo aponta como favorito — de um jeito simples.",
    pill="⚠️ Para curiosidade, não para apostas",
)

model_bundle = load_model()
team_features = load_team_features()

if model_bundle is None or team_features is None:
    st.stop()

feature_names: list[str] = model_bundle["feature_names"]
class_labels: list[str] = model_bundle["class_labels"]
model = model_bundle["model"]

teams = sorted(team_features.index.astype(str))
if len(teams) < 2:
    st.warning("Menos de duas seleções na tabela de referência — não é possível simular.")
    st.stop()

col1, col2 = st.columns(2)
with col1:
    team1 = st.selectbox("Seleção 1 (mandante)", teams, index=0, format_func=team_label)
with col2:
    default_idx = 1 if len(teams) > 1 else 0
    team2 = st.selectbox("Seleção 2 (visitante)", teams, index=default_idx, format_func=team_label)

# Big image-forward matchup header.
st.markdown(
    collapse_html(
        f"""
    <div style="display:flex; align-items:center; justify-content:center; gap:20px;
                padding:14px 0 6px 0; flex-wrap:wrap;">
        <div style="text-align:center; min-width:110px;">
            {flag_img(team1, width=86)}
            <div style="color:#F5F1E6; font-weight:700; margin-top:8px;">{team1}</div>
        </div>
        <div style="color:#E7C24A; font-weight:900; font-size:1.4rem;">VS</div>
        <div style="text-align:center; min-width:110px;">
            {flag_img(team2, width=86)}
            <div style="color:#F5F1E6; font-weight:700; margin-top:8px;">{team2}</div>
        </div>
    </div>
    """
    ),
    unsafe_allow_html=True,
)

is_knockout = st.checkbox("Fase eliminatória (mata-mata)")
simulate = st.button("⚔️ Simular partida", type="primary", width="stretch")


def _pct(value: float) -> str:
    """Format a 0-1 probability as a rounded percentage string."""
    return f"{value * 100:.0f}%"


def _outcome_cards(t1: str, t2: str, p1: float, pd_: float, p2: float) -> str:
    """Build the three big outcome cards (team1 win / draw / team2 win)."""
    most = max((p1, "t1"), (pd_, "draw"), (p2, "t2"))[1]

    def card(active: bool, top_html: str, label: str, pct: str, color: str) -> str:
        ring = f"border:2px solid {color};" if active else "border:1px solid rgba(212,175,55,0.18);"
        crown = "👑 " if active else ""
        return f"""
        <div style="flex:1 1 30%; min-width:96px; background:linear-gradient(160deg,#15382550,#0e241850);
                    {ring} border-radius:16px; padding:14px 10px; text-align:center;">
            <div style="height:34px;">{top_html}</div>
            <div style="color:#b9d0c0; font-size:0.74rem; text-transform:uppercase;
                        letter-spacing:.05em; margin-top:6px;">{crown}{label}</div>
            <div style="color:{color}; font-weight:900; font-size:1.7rem; line-height:1.1;
                        margin-top:2px;">{pct}</div>
        </div>"""

    return collapse_html(f"""
    <div style="display:flex; gap:10px; flex-wrap:wrap;">
        {card(most == "t1", flag_img(t1, 34), "Vitória", _pct(p1), _TEAM1_COLOR)}
        {card(most == "draw", '<span style="font-size:1.7rem;">🤝</span>', "Empate", _pct(pd_), _DRAW_COLOR)}
        {card(most == "t2", flag_img(t2, 34), "Vitória", _pct(p2), _TEAM2_COLOR)}
    </div>""")


def _probability_bar(p1: float, pd_: float, p2: float) -> str:
    """Build a single stacked win-probability bar (team1 / draw / team2)."""
    seg1, segd, seg2 = p1 * 100, pd_ * 100, p2 * 100
    return collapse_html(f"""
    <div style="display:flex; height:26px; border-radius:999px; overflow:hidden;
                margin:14px 0 6px 0; box-shadow:0 2px 8px rgba(0,0,0,.3);">
        <div style="width:{seg1}%; background:{_TEAM1_COLOR};"></div>
        <div style="width:{segd}%; background:{_DRAW_COLOR};"></div>
        <div style="width:{seg2}%; background:{_TEAM2_COLOR};"></div>
    </div>""")


def _head_to_head(t1: str, t2: str, feats1: pd.Series, feats2: pd.Series) -> str:
    """Build a friendly head-to-head of the real, human-readable factors.

    Replaces the technical SHAP chart: for each factor we show both teams'
    value and highlight (in gold) whichever team the factor favours, so a
    general audience can see *why* one side is ahead.
    """
    # (label, value1, value2, higher_is_better)
    rows = [
        ("🔥 Forma recente (pts/jogo)", feats1.get("form", 0.0), feats2.get("form", 0.0), True),
        ("⚽ Gols marcados (média)", feats1.get("avg_goals_scored", 0.0), feats2.get("avg_goals_scored", 0.0), True),
        ("🛡️ Gols sofridos (média)", feats1.get("avg_goals_conceded", 0.0), feats2.get("avg_goals_conceded", 0.0), False),
    ]
    html = ""
    for label, v1, v2, higher_better in rows:
        if v1 == v2:
            lead = "tie"
        elif (v1 > v2) == higher_better:
            lead = "t1"
        else:
            lead = "t2"
        c1 = "#E7C24A" if lead == "t1" else "#b9d0c0"
        c2 = "#E7C24A" if lead == "t2" else "#b9d0c0"
        w1 = "800" if lead == "t1" else "500"
        w2 = "800" if lead == "t2" else "500"
        html += collapse_html(f"""
        <div style="display:flex; align-items:center; gap:8px; padding:9px 0;
                    border-bottom:1px solid rgba(212,175,55,0.12);">
            <div style="flex:0 0 46px; text-align:right; color:{c1}; font-weight:{w1}; font-size:1.05rem;">{v1:.1f}</div>
            <div style="flex:1; text-align:center; color:#b9d0c0; font-size:0.82rem;">{label}</div>
            <div style="flex:0 0 46px; text-align:left; color:{c2}; font-weight:{w2}; font-size:1.05rem;">{v2:.1f}</div>
        </div>""")
    return html


if simulate:
    if team1 == team2:
        st.error("Escolha duas seleções diferentes.")
        st.stop()

    X = build_matchup_features(team1, team2, is_knockout, feature_names, team_features)
    if X is None:
        st.error("Não foi possível montar as features para essa dupla de seleções.")
        st.stop()

    proba = model.predict_proba(X)[0]
    prob_by_label = dict(zip(class_labels, proba, strict=True))
    p1 = float(prob_by_label.get("home_win", 0.0))
    pdraw = float(prob_by_label.get("draw", 0.0))
    p2 = float(prob_by_label.get("away_win", 0.0))

    st.divider()
    section_title("📊 Chances da partida")
    st.markdown(_probability_bar(p1, pdraw, p2), unsafe_allow_html=True)
    st.markdown(_outcome_cards(team1, team2, p1, pdraw, p2), unsafe_allow_html=True)

    st.write("")
    section_title("⚖️ Por que essa previsão?")
    st.caption("Comparação direta dos fatores reais que mais pesam — em dourado, quem leva vantagem.")
    st.markdown(
        collapse_html(
            f"""
        <div style="display:flex; align-items:center; justify-content:space-between;
                    gap:8px; padding-bottom:6px;">
            <div style="display:flex; align-items:center; gap:8px;">{flag_img(team1, 30)}
                <b style="color:#F5F1E6;">{team1}</b></div>
            <div style="display:flex; align-items:center; gap:8px;"><b style="color:#F5F1E6;">{team2}</b>
                {flag_img(team2, 30)}</div>
        </div>
        """
        )
        + _head_to_head(team1, team2, team_features.loc[team1], team_features.loc[team2]),
        unsafe_allow_html=True,
    )

st.divider()
st.caption(
    "⚠️ Modelo treinado em partidas históricas reais da Copa do Mundo (1938–2022). "
    "Use com curiosidade, não com apostas."
)
