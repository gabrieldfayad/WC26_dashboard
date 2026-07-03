"""Calendário — mobile-first match schedule with flag images, scores and filters."""

from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd
import streamlit as st

ROOT_DIR = Path(__file__).resolve().parents[2]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from app.components.data import load_matches
from app.components.style import collapse_html, flag_img, hero_header, team_label
from scripts.utils import find_col

_MONTHS_PT = {
    1: "jan", 2: "fev", 3: "mar", 4: "abr", 5: "mai", 6: "jun",
    7: "jul", 8: "ago", 9: "set", 10: "out", 11: "nov", 12: "dez",
}
_WEEKDAYS_PT = {
    0: "Segunda", 1: "Terça", 2: "Quarta", 3: "Quinta",
    4: "Sexta", 5: "Sábado", 6: "Domingo",
}

hero_header(
    "📅 Calendário",
    "Todos os jogos da Copa — resultados e próximas partidas, com filtro por seleção.",
)

matches = load_matches()
if matches is None:
    st.info("Assim que os dados de partidas estiverem disponíveis, o calendário aparecerá aqui.")
    st.stop()

home_col = find_col(matches, ["home_team", "home", "team_home"])
away_col = find_col(matches, ["away_team", "away", "team_away"])
home_score_col = find_col(matches, ["home_score", "home_goals", "score_home"])
away_score_col = find_col(matches, ["away_score", "away_goals", "score_away"])
round_col = find_col(matches, ["round", "stage", "phase"])
date_col = find_col(matches, ["date", "match_date"])
city_col = find_col(matches, ["city"])
stadium_col = find_col(matches, ["stadium", "venue"])

if not (home_col and away_col and date_col):
    st.warning("Dados insuficientes para montar o calendário.")
    st.stop()

df = matches.copy()
df["_date"] = pd.to_datetime(df[date_col], errors="coerce")
df = df.dropna(subset=["_date"]).sort_values("_date")

# ---- Filters (stack on mobile via global responsive CSS) ----
teams = sorted(set(df[home_col].dropna()) | set(df[away_col].dropna()))
fcol1, fcol2 = st.columns([2, 1])
with fcol1:
    team_filter = st.selectbox(
        "Seleção", ["🌍 Todas as seleções", *teams],
        format_func=lambda t: t if t.startswith("🌍") else team_label(t),
    )
with fcol2:
    status = st.radio("Mostrar", ["Todos", "Próximos", "Disputados"], horizontal=True)

has_score = df[home_score_col].notna() & df[away_score_col].notna() if home_score_col else False
if status == "Próximos":
    df = df[~has_score]
elif status == "Disputados":
    df = df[has_score]
if not team_filter.startswith("🌍"):
    df = df[(df[home_col] == team_filter) | (df[away_col] == team_filter)]

if df.empty:
    st.info("Nenhuma partida encontrada para esse filtro.")
    st.stop()

st.caption(f"{len(df)} partida(s)")


def _match_card(row: pd.Series) -> str:
    """Render one match as a mobile-friendly card (scoreline or 'vs' + venue)."""
    home, away = row[home_col], row[away_col]
    played = home_score_col and pd.notna(row[home_score_col]) and pd.notna(row[away_score_col])
    if played:
        hs, as_ = int(row[home_score_col]), int(row[away_score_col])
        home_gold = "#E7C24A" if hs > as_ else "#F5F1E6"
        away_gold = "#E7C24A" if as_ > hs else "#F5F1E6"
        center = (
            f'<div style="font-weight:900; font-size:1.4rem; color:#E7C24A; white-space:nowrap;">'
            f'{hs} <span style="color:#7e9b89;">-</span> {as_}</div>'
        )
    else:
        home_gold = away_gold = "#F5F1E6"
        center = '<div style="font-weight:800; color:#7e9b89; font-size:0.95rem;">VS</div>'

    meta_bits = []
    if round_col and pd.notna(row.get(round_col)):
        meta_bits.append(str(row[round_col]))
    if not played:
        meta_bits.append(f"{row['_date'].day} {_MONTHS_PT[row['_date'].month]}")
    if stadium_col and pd.notna(row.get(stadium_col)) and str(row.get(stadium_col)).strip():
        venue = str(row[stadium_col])
        if city_col and pd.notna(row.get(city_col)) and str(row.get(city_col)).strip():
            venue += f", {row[city_col]}"
        meta_bits.append(venue)
    meta = " · ".join(meta_bits)

    return collapse_html(f"""
    <div style="background:linear-gradient(160deg,#14372450,#0e241850);
                border:1px solid rgba(212,175,55,0.16); border-radius:14px;
                padding:12px 14px; margin-bottom:10px;">
        <div style="display:flex; align-items:center; gap:10px;">
            <div style="flex:1; display:flex; align-items:center; gap:10px; justify-content:flex-end;
                        text-align:right; min-width:0;">
                <span style="color:{home_gold}; font-weight:700; overflow:hidden;
                             text-overflow:ellipsis; white-space:nowrap;">{home}</span>
                {flag_img(home, 34)}
            </div>
            <div style="flex:0 0 auto; padding:0 4px;">{center}</div>
            <div style="flex:1; display:flex; align-items:center; gap:10px; min-width:0;">
                {flag_img(away, 34)}
                <span style="color:{away_gold}; font-weight:700; overflow:hidden;
                             text-overflow:ellipsis; white-space:nowrap;">{away}</span>
            </div>
        </div>
        <div style="text-align:center; color:#7e9b89; font-size:0.74rem; margin-top:8px;">{meta}</div>
    </div>""")


# ---- Group by day, with a Portuguese date header ----
for day, day_matches in df.groupby(df["_date"].dt.date):
    ts = pd.Timestamp(day)
    header = f"{_WEEKDAYS_PT[ts.weekday()]}, {ts.day} de {_MONTHS_PT[ts.month]}. {ts.year}"
    st.markdown(
        f'<div style="color:#E7C24A; font-weight:800; font-size:0.8rem; text-transform:uppercase;'
        f' letter-spacing:0.06em; margin:16px 0 8px 0; border-bottom:1px solid rgba(212,175,55,0.18);'
        f' padding-bottom:5px;">{header}</div>',
        unsafe_allow_html=True,
    )
    cards = "".join(_match_card(row) for _, row in day_matches.iterrows())
    st.markdown(cards, unsafe_allow_html=True)
