"""Análise por Seleção — radar profile, results timeline, and player stats."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st

ROOT_DIR = Path(__file__).resolve().parents[2]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from app.components.charts import make_radar
from app.components.data import compute_team_summary, load_events, load_matches, load_players
from app.components.style import flag_emoji, hero_header, section_title, team_label
from scripts.utils import find_col

hero_header(
    "🌎 Análise por Seleção",
    "Perfil de desempenho, campanha e elenco de cada uma das 48 seleções.",
)

matches = load_matches()
events = load_events()
players = load_players()

if matches is None:
    st.info("Assim que os dados de partidas estiverem disponíveis, a análise por seleção aparecerá aqui.")
    st.stop()

home_col = find_col(matches, ["home_team", "home", "team_home"])
away_col = find_col(matches, ["away_team", "away", "team_away"])
home_score_col = find_col(matches, ["home_score", "home_goals", "score_home"])
away_score_col = find_col(matches, ["away_score", "away_goals", "score_away"])

if not (home_col and away_col):
    st.warning("Colunas de seleção não encontradas nos dados de partidas.")
    st.stop()

team_summary = compute_team_summary(matches, events)
all_teams = sorted(set(matches[home_col].dropna()) | set(matches[away_col].dropna()))
selected_team = st.selectbox("Selecione uma seleção", all_teams, format_func=team_label)

st.markdown(
    f"<div style='font-size:2.4rem;'>{flag_emoji(selected_team)}</div>", unsafe_allow_html=True
)

st.write("")

col_left, col_right = st.columns([1, 1])

with col_left:
    section_title("📈 Perfil da seleção")
    if not team_summary.empty and selected_team in team_summary["team"].to_numpy():

        def _normalize(series: pd.Series, invert: bool = False) -> pd.Series:
            span = series.max() - series.min()
            scaled = (series - series.min()) / span * 100 if span > 0 else pd.Series(50.0, index=series.index)
            return 100 - scaled if invert else scaled

        summary = team_summary.set_index("team")

        # xG/possession/fair-play only get a real value when a team_stats
        # source was actually merged in — never fabricate a placeholder for
        # them. Build the radar from whichever dimensions have real data.
        dimensions: dict[str, pd.Series] = {
            "Ataque": _normalize(summary["avg_goals_scored"]),
            "Defesa": _normalize(summary["avg_goals_conceded"], invert=True),
            "Aproveitamento": _normalize(summary["points_pct"]),
            "Saldo de gols": _normalize(summary["goal_diff_avg"]),
        }
        if summary["xg_avg"].notna().any():
            dimensions["xG"] = _normalize(summary["xg_avg"])
            efficiency = summary["avg_goals_scored"] / summary["xg_avg"].replace(0, np.nan)
            dimensions["Eficiência"] = _normalize(efficiency.fillna(efficiency.median()))
        if summary["possession_avg"].notna().any():
            dimensions["Posse"] = _normalize(summary["possession_avg"])
        if summary["fair_play_score"].notna().any():
            dimensions["Fair Play"] = _normalize(summary["fair_play_score"])

        if len(dimensions) < len(["Ataque", "Defesa", "Aproveitamento", "Saldo de gols", "xG", "Eficiência", "Fair Play"]):
            st.caption(
                "ℹ️ Posse, xG e Fair Play exigem uma fonte de estatísticas por seleção "
                "que não está disponível nos dados atuais — o radar usa apenas métricas "
                "derivadas diretamente dos placares reais das partidas."
            )

        radar_table = pd.DataFrame(dimensions)
        team_row = radar_table.loc[selected_team].fillna(0).to_dict()
        fig = make_radar(team_row, title=team_label(selected_team))
        st.plotly_chart(fig, width="stretch")
    else:
        st.info("Estatísticas agregadas ainda não disponíveis para esta seleção.")

with col_right:
    section_title("📅 Linha do tempo de resultados")
    if home_score_col and away_score_col:
        team_matches = matches[(matches[home_col] == selected_team) | (matches[away_col] == selected_team)]
        team_matches = team_matches.dropna(subset=[home_score_col, away_score_col])
        date_col = find_col(matches, ["date", "match_date"])
        if date_col and date_col in team_matches.columns:
            team_matches = team_matches.sort_values(date_col)

        if team_matches.empty:
            st.info("Nenhum jogo com resultado disponível ainda para esta seleção.")
        else:
            for _, row in team_matches.iterrows():
                is_home = row[home_col] == selected_team
                opponent = row[away_col] if is_home else row[home_col]
                team_goals = row[home_score_col] if is_home else row[away_score_col]
                opp_goals = row[away_score_col] if is_home else row[home_score_col]
                if team_goals > opp_goals:
                    badge_class, outcome = "badge-win", "Vitória"
                elif team_goals == opp_goals:
                    badge_class, outcome = "badge-draw", "Empate"
                else:
                    badge_class, outcome = "badge-loss", "Derrota"
                date_label = f"{row[date_col]}" if date_col and date_col in row else ""

                st.markdown(
                    f"""
                    <div class="match-row">
                        <div>
                            <span class="badge {badge_class}">{outcome}</span>
                            <span class="teams">&nbsp;vs {team_label(opponent)}</span>
                        </div>
                        <div style="text-align:right;">
                            <div class="score">{int(team_goals)}-{int(opp_goals)}</div>
                            <div class="meta">{date_label}</div>
                        </div>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )
    else:
        st.info("Colunas de placar não encontradas nos dados de partidas.")

st.write("")

section_title(f"👕 Jogadores — {team_label(selected_team)}")
if players is not None:
    team_col = find_col(players, ["team", "team_name", "country"])
    name_col = find_col(players, ["player", "player_name", "name"])
    goals_col = find_col(players, ["goals", "gols"])
    assists_col = find_col(players, ["assists", "assistencias"])
    minutes_col = find_col(players, ["minutes_played", "minutes"])

    if team_col:
        team_players = players[players[team_col] == selected_team]
        display_cols = [c for c in [name_col, goals_col, assists_col, minutes_col] if c]
        if not team_players.empty and display_cols:
            rename_map = {
                name_col: "Jogador",
                goals_col: "Gols",
                assists_col: "Assistências",
                minutes_col: "Minutos",
            }
            table = team_players[display_cols].rename(columns=rename_map)
            sort_col = rename_map.get(goals_col)
            if sort_col in table.columns:
                table = table.sort_values(sort_col, ascending=False)
            st.dataframe(table, width="stretch", hide_index=True)
        else:
            st.info("Nenhum jogador encontrado para esta seleção ainda.")
    else:
        st.warning("Coluna de seleção não encontrada nos dados de jogadores.")
else:
    st.info("Dados de jogadores ainda não disponíveis.")
