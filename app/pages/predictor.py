"""Preditor — simulate a hypothetical matchup and explain the prediction with SHAP."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import shap
import streamlit as st

ROOT_DIR = Path(__file__).resolve().parents[2]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from app.components.data import build_matchup_features, load_model, load_team_features
from app.components.style import flag_emoji, hero_header, section_title, team_label

_SURFACE = "#10281c"
_INK = "#F5F1E6"
_TEAM1_COLOR = "#E7C24A"
_TEAM2_COLOR = "#3987e5"
_DRAW_COLOR = "#7e9b89"

hero_header(
    "🔮 Preditor de Resultados",
    "Escolha duas seleções e veja as probabilidades do modelo — com a explicação por trás.",
    pill="⚠️ Para curiosidade, não para apostas",
)

model_bundle = load_model()
team_features = load_team_features()

if model_bundle is None or team_features is None:
    st.stop()

feature_names: list[str] = model_bundle["feature_names"]
class_labels: list[str] = model_bundle["class_labels"]
model = model_bundle["model"]
model_type: str = model_bundle["model_type"]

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

st.markdown(
    f"""
    <div style="text-align:center; padding: 10px 0 4px 0;">
        <span style="font-size:3rem;">{flag_emoji(team1)}</span>
        <span style="font-size:1.3rem; color:#a9c9b3; margin: 0 14px;">×</span>
        <span style="font-size:3rem;">{flag_emoji(team2)}</span>
    </div>
    """,
    unsafe_allow_html=True,
)

is_knockout = st.checkbox("Fase eliminatória (mata-mata)")

simulate = st.button("⚔️ Simular partida", type="primary", width="stretch")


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

    team1_win = float(prob_by_label.get("home_win", 0.0))
    draw = float(prob_by_label.get("draw", 0.0))
    team2_win = float(prob_by_label.get("away_win", 0.0))

    st.divider()
    section_title("📊 Probabilidades")

    fig = go.Figure()
    fig.add_trace(
        go.Bar(
            y=[f"Vitória {team_label(team1)}", "Empate", f"Vitória {team_label(team2)}"],
            x=[team1_win * 100, draw * 100, team2_win * 100],
            orientation="h",
            marker_color=[_TEAM1_COLOR, _DRAW_COLOR, _TEAM2_COLOR],
            text=[f"{p * 100:.1f}%" for p in (team1_win, draw, team2_win)],
            textposition="outside",
            textfont={"color": _INK},
        )
    )
    fig.update_layout(
        paper_bgcolor=_SURFACE,
        plot_bgcolor=_SURFACE,
        font={"color": _INK, "family": "system-ui, sans-serif"},
        xaxis={"range": [0, 100], "title": "Probabilidade (%)", "gridcolor": "#1f4030"},
        yaxis={"autorange": "reversed"},
        margin={"l": 120, "r": 40, "t": 20, "b": 40},
        showlegend=False,
        height=300,
    )
    st.plotly_chart(fig, width="stretch")

    st.divider()
    section_title("🔍 O que mais influenciou essa previsão")

    if model_type == "xgboost":
        predicted_idx = int(np.argmax(proba))
        explainer = shap.TreeExplainer(model)
        shap_values = np.array(explainer.shap_values(X))  # (1, n_features, n_classes)
        base_values = explainer.expected_value
        base_value = (
            base_values[predicted_idx] if isinstance(base_values, (list, np.ndarray)) else base_values
        )

        explanation = shap.Explanation(
            values=shap_values[0, :, predicted_idx],
            base_values=base_value,
            data=X.iloc[0].to_numpy(),
            feature_names=feature_names,
        )

        import matplotlib.pyplot as plt

        plt.style.use("dark_background")
        fig_waterfall = plt.figure(figsize=(8, 5))
        shap.plots.waterfall(explanation, show=False, max_display=len(feature_names))
        fig_waterfall.patch.set_facecolor(_SURFACE)
        st.pyplot(fig_waterfall, width="stretch")
        plt.close(fig_waterfall)
    else:
        st.info(
            f"Explicação SHAP disponível apenas para o modelo XGBoost. "
            f"O modelo atualmente selecionado é '{model_type}'."
        )

st.divider()
st.caption(
    "⚠️ Modelo treinado em partidas históricas reais da Copa do Mundo (1938–2022). "
    "Use com curiosidade, não com apostas."
)
