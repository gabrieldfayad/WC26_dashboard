"""Visão Geral — tournament-wide KPIs, top scorers, xG, standings, and bracket."""

from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd
import streamlit as st

ROOT_DIR = Path(__file__).resolve().parents[2]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from app.components.charts import make_bar_chart, make_heatmap_goals, make_scatter_xg
from app.components.data import compute_team_summary, load_events, load_matches, load_players
from app.components.style import (
    hero_header,
    render_bracket_simulator,
    render_stat_cards,
    section_title,
    team_label,
)
from scripts.utils import find_col

matches = load_matches()
events = load_events()
players = load_players()

if matches is None:
    hero_header("🏆 Copa do Mundo FIFA 2026", "Painel analítico do torneio")
    st.info("Assim que os dados de partidas estiverem disponíveis, o resumo do torneio aparecerá aqui.")
    st.stop()

home_score_col = find_col(matches, ["home_score", "home_goals", "score_home"])
away_score_col = find_col(matches, ["away_score", "away_goals", "score_away"])

if home_score_col and away_score_col:
    played = matches.dropna(subset=[home_score_col, away_score_col])
    total_goals = int((played[home_score_col] + played[away_score_col]).sum())
    avg_goals = total_goals / len(played) if len(played) else 0.0
    margins = (played[home_score_col] - played[away_score_col]).abs()
    biggest_win = int(margins.max()) if len(margins) else 0
else:
    played = matches.iloc[0:0]
    total_goals, avg_goals, biggest_win = 0, 0.0, 0

hero_header(
    "🏆 Copa do Mundo FIFA 2026",
    "Painel analítico do torneio — gols, artilharia, classificação e chaveamento em tempo real.",
    pill=f"⚽ {len(played)} de {len(matches)} partidas disputadas",
)

has_card_data = False
total_cards = 0
if events is not None:
    type_col = find_col(events, ["event_type", "type"])
    if type_col:
        card_mask = events[type_col].astype(str).str.contains("card", case=False, na=False)
        has_card_data = bool(card_mask.any())
        total_cards = int(card_mask.sum())

fourth_card = (
    ("🟨", f"{total_cards:,}".replace(",", "."), "Total de cartões")
    if has_card_data
    else ("🎟️", f"{len(played):,}".replace(",", "."), "Partidas disputadas")
)

render_stat_cards(
    [
        ("⚽", f"{total_goals:,}".replace(",", "."), "Total de gols"),
        ("📊", f"{avg_goals:.2f}", "Média de gols/jogo"),
        ("🔥", f"{biggest_win} gols", "Maior goleada (saldo)"),
        fourth_card,
    ]
)

st.write("")

col_left, col_right = st.columns(2)

with col_left:
    section_title("⭐ Artilharia")
    if players is not None:
        goals_col = find_col(players, ["goals", "gols"])
        name_col = find_col(players, ["player", "player_name", "name"])
        team_col = find_col(players, ["team", "team_name", "country"])
        if goals_col and name_col:
            top_scorers = (
                players.groupby([name_col] + ([team_col] if team_col else []))[goals_col]
                .sum()
                .reset_index()
                .nlargest(10, goals_col)
            )
            if team_col:
                top_scorers["label"] = top_scorers.apply(
                    lambda r: f"{team_label(r[team_col])} · {r[name_col]}", axis=1
                )
            else:
                top_scorers["label"] = top_scorers[name_col]
            fig = make_bar_chart(top_scorers, x=goals_col, y="label", title="Top 10 artilheiros")
            st.plotly_chart(fig, width="stretch")
        else:
            st.warning("Colunas de gols/jogador não encontradas nos dados de jogadores.")
    else:
        st.info("Dados de jogadores ainda não disponíveis.")

with col_right:
    section_title("🎯 xG esperado vs. gols reais")
    st.caption("Times acima da linha pontuada marcaram mais do que o esperado; abaixo, menos.")
    team_summary = compute_team_summary(matches, events)
    if not team_summary.empty and team_summary["xg_avg"].notna().any():
        fig = make_scatter_xg(team_summary)
        st.plotly_chart(fig, width="stretch")
    else:
        st.info("Dados de xG por seleção ainda não disponíveis.")

st.write("")

section_title("⏱️ Gols por faixa de minuto")
if events is not None:
    minute_col = find_col(events, ["minute", "min"])
    type_col = find_col(events, ["event_type", "type"])
    if minute_col and type_col:
        goals = events[events[type_col].astype(str).str.contains("goal", case=False, na=False)]
        if not goals.empty:
            fig = make_heatmap_goals(goals, minute_col=minute_col)
            st.plotly_chart(fig, width="stretch")
        else:
            st.info("Nenhum gol registrado nos eventos disponíveis ainda.")
    else:
        st.warning("Colunas de minuto/tipo de evento não encontradas.")
else:
    st.info("Dados de eventos ainda não disponíveis.")

st.write("")

section_title("🥇 Classificação por grupo")
st.caption("Os dois primeiros colocados de cada grupo (destacados) avançam para o mata-mata.")
group_col = find_col(matches, ["group", "grupo"])
if group_col and home_score_col and away_score_col:
    home_col = find_col(matches, ["home_team", "home", "team_home"])
    away_col = find_col(matches, ["away_team", "away", "team_away"])
    grouped_matches = played.dropna(subset=[group_col])

    rows = []
    for _, row in grouped_matches.iterrows():
        hs, as_ = row[home_score_col], row[away_score_col]
        rows.append(
            {
                "group": row[group_col],
                "team": row[home_col],
                "points": 3 if hs > as_ else (1 if hs == as_ else 0),
                "goals_for": hs,
                "goals_against": as_,
            }
        )
        rows.append(
            {
                "group": row[group_col],
                "team": row[away_col],
                "points": 3 if as_ > hs else (1 if hs == as_ else 0),
                "goals_for": as_,
                "goals_against": hs,
            }
        )
    standings = pd.DataFrame(rows)
    if standings.empty:
        st.info("Nenhum resultado de fase de grupos disponível ainda.")
    else:
        table = (
            standings.groupby(["group", "team"])
            .agg(pontos=("points", "sum"), gp=("goals_for", "sum"), gc=("goals_against", "sum"))
            .assign(sg=lambda d: d["gp"] - d["gc"])
            .reset_index()
            .sort_values(["group", "pontos", "sg"], ascending=[True, False, False])
        )
        table["Seleção"] = table["team"].map(team_label)
        for num_col in ("pontos", "gp", "gc", "sg"):
            table[num_col] = table[num_col].astype(int)
        table = table.rename(
            columns={"pontos": "Pts", "gp": "GP", "gc": "GC", "sg": "SG"}
        )

        group_names = sorted(table["group"].unique())
        n_cols = 4
        for i in range(0, len(group_names), n_cols):
            row_groups = group_names[i : i + n_cols]
            cols = st.columns(len(row_groups))
            for col, group_name in zip(cols, row_groups, strict=True):
                with col:
                    st.markdown(f"**Grupo {group_name}**")
                    group_df = (
                        table[table["group"] == group_name][["Seleção", "Pts", "GP", "GC", "SG"]]
                        .reset_index(drop=True)
                    )

                    def _highlight_qualified(row: pd.Series) -> list[str]:
                        is_qualified = row.name < 2
                        style = "background-color: rgba(27,175,122,0.22); font-weight: 600;" if is_qualified else ""
                        return [style] * len(row)

                    st.dataframe(
                        group_df.style.apply(_highlight_qualified, axis=1),
                        width="stretch",
                        hide_index=True,
                        column_config={
                            "Seleção": st.column_config.TextColumn(width="medium"),
                            "Pts": st.column_config.NumberColumn(width="small"),
                            "GP": st.column_config.NumberColumn(width="small"),
                            "GC": st.column_config.NumberColumn(width="small"),
                            "SG": st.column_config.NumberColumn(width="small"),
                        },
                    )
else:
    st.info("Dados de grupo/resultado ainda não disponíveis para montar a classificação.")

st.write("")

section_title("🏆 Simule o chaveamento do mata-mata")
st.caption(
    "Clique no vencedor de cada confronto — sua escolha avança automaticamente para a "
    "próxima fase. Jogos já disputados mostram o resultado real e não são editáveis."
)
render_bracket_simulator(matches)
