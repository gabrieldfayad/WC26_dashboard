"""Shared visual identity: global CSS injection, flag emoji lookup, and small styled widgets.

This is what gives the dashboard its own look instead of default Streamlit
chrome — a dark pitch-green/gold theme, card-style KPIs, and country flags
next to team names so the app reads well for a general audience, not just
people comfortable staring at a raw dataframe.
"""

from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd
import streamlit as st

_ROOT_DIR = Path(__file__).resolve().parents[2]
if str(_ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(_ROOT_DIR))

from scripts.utils import find_col  # noqa: E402

KNOCKOUT_ROUND_ORDER: list[str] = [
    "Round of 32",
    "Round of 16",
    "Quarter-final",
    "Semi-final",
    "Third place",
    "Final",
]

# National-team name -> ISO 3166-1 alpha-2 code, used to build flag emoji
# programmatically (each letter maps to a Unicode regional-indicator symbol).
_ISO_CODES: dict[str, str] = {
    "United States": "US", "Canada": "CA", "Mexico": "MX",
    "Brazil": "BR", "Argentina": "AR", "Uruguay": "UY", "Chile": "CL",
    "Colombia": "CO", "Peru": "PE", "Ecuador": "EC", "Paraguay": "PY",
    "Bolivia": "BO", "Venezuela": "VE",
    "France": "FR", "Germany": "DE", "Spain": "ES", "Italy": "IT",
    "Portugal": "PT", "Netherlands": "NL", "Belgium": "BE", "Croatia": "HR",
    "Switzerland": "CH", "Poland": "PL", "Serbia": "RS", "Denmark": "DK",
    "Sweden": "SE", "Norway": "NO", "Austria": "AT", "Ireland": "IE",
    "Czechia": "CZ", "Ukraine": "UA", "Turkey": "TR", "Greece": "GR",
    "Hungary": "HU", "Romania": "RO", "Russia": "RU", "Slovakia": "SK",
    "Slovenia": "SI", "Finland": "FI", "Iceland": "IS", "Bosnia and Herzegovina": "BA",
    "Morocco": "MA", "Senegal": "SN", "Ghana": "GH", "Nigeria": "NG",
    "Cameroon": "CM", "Tunisia": "TN", "Algeria": "DZ", "Egypt": "EG",
    "South Africa": "ZA", "Ivory Coast": "CI", "Côte d'Ivoire": "CI",
    "Mali": "ML", "Cape Verde": "CV", "Jordan": "JO",
    "Japan": "JP", "South Korea": "KR", "Australia": "AU", "Iran": "IR",
    "Saudi Arabia": "SA", "Qatar": "QA", "Iraq": "IQ", "United Arab Emirates": "AE",
    "China": "CN", "Uzbekistan": "UZ", "New Zealand": "NZ", "India": "IN",
    "Costa Rica": "CR", "Jamaica": "JM", "Panama": "PA", "Honduras": "HN",
    "Curaçao": "CW", "Curacao": "CW", "Haiti": "HT", "Suriname": "SR",
    "Guatemala": "GT", "El Salvador": "SV", "Trinidad and Tobago": "TT",
    # Historical / defunct nations that appear in pre-2026 World Cup data.
    "Angola": "AO", "Bulgaria": "BG", "Cuba": "CU", "DR Congo": "CD",
    "Israel": "IL", "Kuwait": "KW", "North Korea": "KP",
    "Northern Ireland": "GB", "Republic of Ireland": "IE", "Togo": "TG",
    "West Germany": "DE", "East Germany": "DE", "Zaire": "CD",
}

# No current flag exists for these (dissolved states/territories) — map to
# the closest historical successor flag as a visual stand-in.
_ISO_CODES.update(
    {
        "Czechoslovakia": "CZ",
        "Soviet Union": "RU",
        "Yugoslavia": "RS",
        "Serbia and Montenegro": "RS",
        "Dutch East Indies": "ID",
    }
)

# Subdivision teams (England/Scotland/Wales) don't have ISO country codes —
# they use special Unicode "tag sequence" flags.
_SPECIAL_FLAGS: dict[str, str] = {
    "England": "🏴󠁧󠁢󠁥󠁮󠁧󠁿",
    "Scotland": "🏴󠁧󠁢󠁳󠁣󠁴󠁿",
    "Wales": "🏴󠁧󠁢󠁷󠁬󠁳󠁿",
}


def flag_emoji(team_name: str | None) -> str:
    """Look up a national team's flag emoji.

    Args:
        team_name: Team/country name (English spelling).

    Returns:
        A flag emoji, or a plain white flag if the team isn't in the lookup
        table (never raises — this is a cosmetic touch, not critical data).
    """
    if not team_name:
        return "🏳️"
    if team_name in _SPECIAL_FLAGS:
        return _SPECIAL_FLAGS[team_name]
    code = _ISO_CODES.get(team_name)
    if not code:
        return "🏳️"
    return "".join(chr(0x1F1E6 + ord(c) - ord("A")) for c in code)


def team_label(team_name: str | None) -> str:
    """Format a team name with its flag emoji for display.

    Args:
        team_name: Team/country name.

    Returns:
        ``"🇧🇷 Brazil"``-style label, or the bare name if unknown.
    """
    if not team_name:
        return "—"
    return f"{flag_emoji(team_name)} {team_name}"


def inject_global_css() -> None:
    """Inject the dashboard's shared CSS (cards, badges, headers). Call once per page."""
    st.markdown(
        """
        <style>
        @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;600;800&display=swap');

        html, body, [class*="css"] { font-family: 'Inter', system-ui, sans-serif; }

        /* KPI hero cards */
        .stat-card {
            background: linear-gradient(155deg, #163a28 0%, #0e2419 100%);
            border: 1px solid rgba(212,175,55,0.25);
            border-left: 4px solid #D4AF37;
            border-radius: 14px;
            padding: 18px 20px;
            height: 100%;
        }
        .stat-card .stat-icon { font-size: 1.6rem; line-height: 1; margin-bottom: 6px; }
        .stat-card .stat-value {
            font-size: 2.1rem; font-weight: 800; color: #F5F1E6; line-height: 1.15;
        }
        .stat-card .stat-label {
            font-size: 0.82rem; color: #a9c9b3; text-transform: uppercase;
            letter-spacing: 0.05em; margin-top: 4px;
        }

        /* Section headers with a gold rule */
        .section-title {
            font-weight: 800; font-size: 1.3rem; color: #F5F1E6;
            border-bottom: 2px solid #D4AF37; padding-bottom: 6px; margin: 0.4rem 0 1rem 0;
        }

        /* Result badges (win/draw/loss) */
        .badge { display: inline-block; padding: 2px 10px; border-radius: 999px;
                 font-size: 0.78rem; font-weight: 700; color: #0B1F17; }
        .badge-win { background: #1baf7a; }
        .badge-draw { background: #c3c2b7; }
        .badge-loss { background: #e66767; }

        /* Match strip (results timeline) */
        .match-row {
            display: flex; align-items: center; justify-content: space-between;
            background: #123524; border: 1px solid rgba(212,175,55,0.15);
            border-radius: 10px; padding: 10px 16px; margin-bottom: 8px;
        }
        .match-row .teams { font-weight: 600; color: #F5F1E6; }
        .match-row .score { font-weight: 800; color: #D4AF37; font-size: 1.05rem; }
        .match-row .meta { color: #a9c9b3; font-size: 0.78rem; }

        /* Bracket */
        .bracket-round-title {
            text-align: center; color: #D4AF37; font-weight: 700;
            font-size: 0.8rem; text-transform: uppercase; letter-spacing: 0.08em;
            margin-bottom: 6px;
        }
        .bracket-match {
            background: #123524; border: 1px solid rgba(212,175,55,0.2);
            border-radius: 8px; padding: 6px 10px; margin-bottom: 10px; font-size: 0.85rem;
        }
        .bracket-match .team { display: flex; justify-content: space-between; color: #F5F1E6; }
        .bracket-match .team.winner { color: #D4AF37; font-weight: 700; }
        </style>
        """,
        unsafe_allow_html=True,
    )


def render_stat_cards(cards: list[tuple[str, str, str]]) -> None:
    """Render a row of icon-led KPI cards (replacement for plain ``st.metric``).

    Args:
        cards: List of ``(icon, value, label)`` tuples, e.g. ``("⚽", "187", "Total de gols")``.
    """
    columns = st.columns(len(cards))
    for col, (icon, value, label) in zip(columns, cards, strict=True):
        with col:
            st.markdown(
                f"""
                <div class="stat-card">
                    <div class="stat-icon">{icon}</div>
                    <div class="stat-value">{value}</div>
                    <div class="stat-label">{label}</div>
                </div>
                """,
                unsafe_allow_html=True,
            )


def section_title(text: str) -> None:
    """Render a styled section header with a gold underline.

    Args:
        text: Header text.
    """
    st.markdown(f'<div class="section-title">{text}</div>', unsafe_allow_html=True)


# Fixed bracket topology for the 2026 World Cup (48 teams, matches numbered
# 73-103 by FIFA), parsed directly from the wikitext of the "2026 FIFA World
# Cup knockout stage" Wikipedia article (the {{score link|...|Match N}}
# fields), not inferred or guessed — an earlier attempt at getting this via
# a summarized web fetch produced a plausible-looking but WRONG mapping that
# didn't match the already-known Round of 16 pairings, so this was rebuilt
# from the raw wikitext to be certain it's right.
_R16_FEEDS: dict[int, tuple[int, int]] = {
    89: (75, 78), 90: (73, 76), 91: (74, 77), 92: (79, 80),
    93: (83, 84), 94: (81, 82), 95: (86, 88), 96: (85, 87),
}
_QF_FEEDS: dict[int, tuple[int, int]] = {
    97: (89, 90), 98: (93, 94), 99: (91, 92), 100: (95, 96),
}
_SF_FEEDS: dict[int, tuple[int, int]] = {101: (97, 98), 102: (99, 100)}
_FINAL_FEEDS: dict[str, tuple[int, int]] = {"FINAL": (101, 102)}
_THIRD_PLACE_FEEDS = (101, 102)  # uses the LOSERS of both semifinals

_BRACKET_FEEDS: dict[int | str, tuple[int, int]] = {
    **_R16_FEEDS,
    **_QF_FEEDS,
    **_SF_FEEDS,
    **_FINAL_FEEDS,
}
_ROUND_LABEL: dict[int | str, str] = {
    **{m: "Round of 16" for m in _R16_FEEDS},
    **{m: "Quarter-final" for m in _QF_FEEDS},
    **{m: "Semi-final" for m in _SF_FEEDS},
    "FINAL": "Final",
}


def render_bracket_simulator(matches: pd.DataFrame) -> None:
    """Render the knockout bracket, letting the user pick a winner for every
    match that isn't decided yet and cascading that pick forward through the
    bracket (Round of 32 → Round of 16 → Quarter-final → Semi-final → Final).

    Matches already played show their real result and are not editable.
    Matches with two known teams but no result yet get a pick — either
    because it's a real fixture waiting to be played (Round of 32 teams are
    always known already) or because it only exists at all once the user has
    picked winners for both of its feeder matches. Rounds the user hasn't
    reached yet (a feeder match still undecided) show as "Aguardando".

    Args:
        matches: Matches table (raw or cleaned) with round/team/score/match_id columns.
    """
    round_col = find_col(matches, ["round", "stage", "phase"])
    home_col = find_col(matches, ["home_team", "home", "team_home"])
    away_col = find_col(matches, ["away_team", "away", "team_away"])
    home_score_col = find_col(matches, ["home_score", "home_goals", "score_home"])
    away_score_col = find_col(matches, ["away_score", "away_goals", "score_away"])
    match_id_col = find_col(matches, ["match_id", "id"])

    if not all([round_col, home_col, away_col, home_score_col, away_score_col, match_id_col]):
        st.info("Dados insuficientes para montar o chaveamento interativo.")
        return

    r32 = matches[matches[round_col] == "Round of 32"]
    if r32.empty:
        st.info("O mata-mata ainda não começou.")
        return

    r32_lookup: dict[int, tuple[str, str, float, float]] = {}
    for _, row in r32.iterrows():
        try:
            mid = int(row[match_id_col])
        except (TypeError, ValueError):
            continue
        r32_lookup[mid] = (row[home_col], row[away_col], row[home_score_col], row[away_score_col])

    # A handful of Round of 32 matches were level after 90 minutes and went to
    # a penalty shootout in real life — our scraped score is just the 90-minute
    # score, so it can't say who won. But the real Round of 16 fixture list
    # already reveals who actually advanced (a team can only be in one branch
    # of the bracket), so use that as a tiebreak instead of leaving it unknown.
    post_r32_rounds = KNOCKOUT_ROUND_ORDER[KNOCKOUT_ROUND_ORDER.index("Round of 32") + 1 :]
    later_rounds = matches[matches[round_col].isin(post_r32_rounds)]
    advanced_teams = set(later_rounds[home_col].dropna()) | set(later_rounds[away_col].dropna())

    memo: dict[int | str, tuple[str | None, str | None, str | None, bool]] = {}

    def resolve(mid: int | str) -> tuple[str | None, str | None, str | None, bool]:
        """Returns (team1, team2, winner, is_real_result)."""
        if mid in memo:
            return memo[mid]
        if mid in r32_lookup:
            t1, t2, s1, s2 = r32_lookup[mid]
            if pd.notna(s1) and pd.notna(s2):
                if s1 > s2:
                    winner = t1
                elif s2 > s1:
                    winner = t2
                elif t1 in advanced_teams and t2 not in advanced_teams:
                    winner = t1  # decided on penalties; real R16 data confirms who advanced
                elif t2 in advanced_teams and t1 not in advanced_teams:
                    winner = t2
                else:
                    winner = None
                result = (t1, t2, winner, True)
            else:
                result = (t1, t2, st.session_state.get(f"bk_pick_{mid}"), False)
        else:
            a, b = _BRACKET_FEEDS[mid]
            _, _, wa, _ = resolve(a)
            _, _, wb, _ = resolve(b)
            if wa is None or wb is None:
                result = (None, None, None, False)
            else:
                result = (wa, wb, st.session_state.get(f"bk_pick_{mid}"), False)
        memo[mid] = result
        return result

    def render_match(mid: int | str) -> None:
        t1, t2, winner, is_real = resolve(mid)
        if t1 is None or t2 is None:
            st.markdown(
                '<div class="bracket-match" style="opacity:0.5;">'
                "<div class=\"team\">Aguardando fase anterior</div></div>",
                unsafe_allow_html=True,
            )
            return

        if is_real:
            t1_score, t2_score = r32_lookup[mid][2], r32_lookup[mid][3]
            home_wins = winner == t1
            away_wins = winner == t2
            penalties_note = (
                "<div style='font-size:0.68rem; color:#a9c9b3; text-align:center;'>"
                "decidido nos pênaltis</div>"
                if t1_score == t2_score and winner
                else ""
            )
            st.markdown(
                f"""
                <div class="bracket-match">
                    <div class="team {'winner' if home_wins else ''}">
                        <span>{team_label(t1)}</span><span>{int(t1_score)}</span>
                    </div>
                    <div class="team {'winner' if away_wins else ''}">
                        <span>{team_label(t2)}</span><span>{int(t2_score)}</span>
                    </div>
                    {penalties_note}
                </div>
                """,
                unsafe_allow_html=True,
            )
            return

        col1, col2 = st.columns(2)
        with col1:
            if st.button(
                team_label(t1),
                key=f"btn_{mid}_1",
                type="primary" if winner == t1 else "secondary",
                width="stretch",
            ):
                st.session_state[f"bk_pick_{mid}"] = t1
                st.rerun()
        with col2:
            if st.button(
                team_label(t2),
                key=f"btn_{mid}_2",
                type="primary" if winner == t2 else "secondary",
                width="stretch",
            ):
                st.session_state[f"bk_pick_{mid}"] = t2
                st.rerun()

    # --- Round of 32 (always concrete teams; real results shown, rest pickable) ---
    st.markdown(
        '<div class="bracket-round-title">Round of 32</div>', unsafe_allow_html=True
    )
    r32_ids = sorted(r32_lookup)
    cols = st.columns(4)
    for i, mid in enumerate(r32_ids):
        with cols[i % 4]:
            render_match(mid)

    # --- Round of 16 through Final ---
    for round_name, feeds in (
        ("Round of 16", _R16_FEEDS),
        ("Quarter-final", _QF_FEEDS),
        ("Semi-final", _SF_FEEDS),
        ("Final", _FINAL_FEEDS),
    ):
        st.write("")
        st.markdown(
            f'<div class="bracket-round-title">{round_name}</div>', unsafe_allow_html=True
        )
        ids = list(feeds)
        n_cols = min(len(ids), 4)
        cols = st.columns(n_cols)
        for i, mid in enumerate(ids):
            with cols[i % n_cols]:
                render_match(mid)

    # --- Champion + third place ---
    _, _, champion, _ = resolve("FINAL")
    st.write("")
    if champion:
        st.markdown(
            f"""
            <div style="text-align:center; padding: 16px; background: linear-gradient(155deg, #1a4a30, #0e2419);
                        border: 2px solid #D4AF37; border-radius: 14px;">
                <div style="font-size:0.85rem; color:#a9c9b3; text-transform:uppercase; letter-spacing:0.08em;">
                    Campeão simulado
                </div>
                <div style="font-size:2rem; margin-top:6px;">{flag_emoji(champion)}</div>
                <div style="font-size:1.4rem; font-weight:800; color:#D4AF37;">{champion}</div>
            </div>
            """,
            unsafe_allow_html=True,
        )
    else:
        st.info("Escolha os vencedores acima para descobrir o campeão simulado.")

    t1_101, t2_101, w101, _ = resolve(101)
    t1_102, t2_102, w102, _ = resolve(102)
    if w101 and w102:
        loser_101 = t2_101 if w101 == t1_101 else t1_101
        loser_102 = t2_102 if w102 == t1_102 else t1_102
        st.write("")
        st.markdown(
            '<div class="bracket-round-title">Disputa do 3º lugar</div>', unsafe_allow_html=True
        )
        col = st.columns(4)[0]
        with col:
            memo["THIRD"] = (loser_101, loser_102, st.session_state.get("bk_pick_THIRD"), False)
            render_match("THIRD")
