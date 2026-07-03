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


# flagcdn.com serves real flag images by code; the home nations need the
# special GB subdivision codes rather than an ISO country code.
_FLAGCDN_OVERRIDE: dict[str, str] = {
    "England": "gb-eng",
    "Scotland": "gb-sct",
    "Wales": "gb-wls",
}


def collapse_html(html: str) -> str:
    """Strip per-line indentation from an HTML string so ``st.markdown`` renders it.

    Streamlit's Markdown parser treats lines indented 4+ spaces as a code
    block, which makes indented multi-line HTML show up as literal text. This
    flattens the string to a single line so any dynamically-built HTML renders.

    Args:
        html: Multi-line HTML string.

    Returns:
        The same HTML with newlines and leading whitespace removed.
    """
    return "".join(line.strip() for line in html.splitlines())


def flag_img(team_name: str | None, width: int = 44) -> str:
    """Return an ``<img>`` tag with the team's real flag (from flagcdn.com).

    Nicer than the emoji flag for larger, image-forward layouts (match cards,
    calendar, predictor matchup). Falls back to the emoji wrapped in a span
    when the team has no known country code.

    Args:
        team_name: Team/country name.
        width: Rendered width in px (height scales to keep the ratio).

    Returns:
        An HTML string safe to drop into an ``st.markdown(..., unsafe_allow_html=True)``.
    """
    if not team_name:
        return f'<span style="font-size:{width}px;line-height:1;">🏳️</span>'

    code = _FLAGCDN_OVERRIDE.get(team_name)
    if code is None:
        iso = _ISO_CODES.get(team_name)
        code = iso.lower() if iso else None
    if code is None:
        return f'<span style="font-size:{int(width * 0.7)}px;line-height:1;">{flag_emoji(team_name)}</span>'

    return (
        f'<img src="https://flagcdn.com/w160/{code}.png" width="{width}" '
        f'style="height:auto;border-radius:4px;vertical-align:middle;'
        f'box-shadow:0 1px 4px rgba(0,0,0,.45);" alt="{team_name}" '
        f'loading="lazy" />'
    )


def inject_global_css() -> None:
    """Inject the dashboard's shared design system (colors, cards, responsive rules).

    Call once per page. Defines a small set of CSS variables (green/gold World
    Cup identity) and component styles, plus mobile media queries that make
    Streamlit's normally-fixed column rows wrap and stack on narrow screens.
    """
    st.markdown(
        """
        <style>
        @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800;900&display=swap');

        :root {
            --pitch-0: #0a1f16;   /* deepest background */
            --pitch-1: #10281c;   /* card surface */
            --pitch-2: #16382650; /* subtle fill */
            --line: rgba(212,175,55,0.18);
            --line-strong: rgba(212,175,55,0.45);
            --gold: #E7C24A;
            --gold-deep: #C99A2E;
            --ink: #F5F1E6;
            --ink-soft: #b9d0c0;
            --ink-mut: #7e9b89;
            --win: #29c08a;
            --loss: #ec6a6a;
            --draw: #cbb56b;
            --radius: 16px;
            --shadow: 0 6px 20px rgba(0,0,0,0.28);
        }

        html, body, [class*="css"], .stApp, button, input, select, textarea {
            font-family: 'Inter', system-ui, -apple-system, sans-serif;
        }

        /* Ambient World-Cup gradient behind everything */
        .stApp {
            background:
                radial-gradient(1200px 600px at 15% -5%, #17462e33 0%, transparent 55%),
                radial-gradient(1000px 500px at 100% 0%, #2a220b40 0%, transparent 50%),
                var(--pitch-0);
        }

        /* Tighten Streamlit's default top padding, keep breathing room */
        .block-container { padding-top: 2.2rem; padding-bottom: 3rem; max-width: 1200px; }

        /* Headings */
        h1, .stMarkdown h1 {
            font-weight: 900; letter-spacing: -0.02em;
            font-size: clamp(1.5rem, 4.5vw, 2.3rem);
        }
        h2, h3 { font-weight: 800; letter-spacing: -0.01em; }

        /* ---- KPI stat cards ---- */
        .stat-card {
            position: relative;
            background: linear-gradient(160deg, #17402b 0%, #0e2418 100%);
            border: 1px solid var(--line);
            border-radius: var(--radius);
            padding: clamp(14px, 2.5vw, 20px);
            height: 100%;
            box-shadow: var(--shadow);
            overflow: hidden;
            transition: transform .15s ease, border-color .15s ease;
        }
        .stat-card::before {
            content: ""; position: absolute; left: 0; top: 0; bottom: 0; width: 4px;
            background: linear-gradient(var(--gold), var(--gold-deep));
        }
        .stat-card:hover { transform: translateY(-2px); border-color: var(--line-strong); }
        .stat-card .stat-icon { font-size: clamp(1.3rem, 3vw, 1.7rem); line-height: 1; }
        .stat-card .stat-value {
            font-size: clamp(1.5rem, 5vw, 2.2rem); font-weight: 900; color: var(--ink);
            line-height: 1.1; margin-top: 6px; letter-spacing: -0.02em;
        }
        .stat-card .stat-label {
            font-size: clamp(0.68rem, 1.8vw, 0.8rem); color: var(--ink-soft);
            text-transform: uppercase; letter-spacing: 0.06em; margin-top: 4px; font-weight: 600;
        }

        /* ---- Section headers ---- */
        .section-title {
            font-weight: 800; font-size: clamp(1.05rem, 3vw, 1.3rem); color: var(--ink);
            display: flex; align-items: center; gap: 8px;
            margin: 0.6rem 0 0.9rem 0; padding-bottom: 8px;
            border-bottom: 2px solid var(--line-strong);
        }

        /* ---- Result badges ---- */
        .badge { display: inline-block; padding: 2px 11px; border-radius: 999px;
                 font-size: 0.74rem; font-weight: 800; color: #06130d; letter-spacing: .02em; }
        .badge-win { background: var(--win); }
        .badge-draw { background: var(--draw); }
        .badge-loss { background: var(--loss); color: #fff; }

        /* ---- Match strip (results timeline) ---- */
        .match-row {
            display: flex; align-items: center; justify-content: space-between;
            gap: 12px; background: linear-gradient(160deg, #14372450, #0e241850);
            border: 1px solid var(--line); border-radius: 12px;
            padding: 10px 16px; margin-bottom: 8px;
        }
        .match-row .teams { font-weight: 600; color: var(--ink); }
        .match-row .score { font-weight: 900; color: var(--gold); font-size: 1.1rem; }
        .match-row .meta { color: var(--ink-mut); font-size: 0.76rem; }

        /* ---- Bracket ---- */
        .bracket-round-title {
            text-align: center; color: var(--gold); font-weight: 800;
            font-size: 0.72rem; text-transform: uppercase; letter-spacing: 0.1em;
            margin: 0 0 8px 0; padding: 4px 0; border-bottom: 1px solid var(--line);
        }
        .bracket-match {
            background: linear-gradient(160deg, #15382550, #0e241850);
            border: 1px solid var(--line); border-radius: 10px;
            padding: 7px 11px; margin-bottom: 10px; font-size: 0.85rem;
            box-shadow: 0 2px 8px rgba(0,0,0,0.18);
        }
        .bracket-match .team {
            display: flex; justify-content: space-between; gap: 8px; color: var(--ink-soft);
            padding: 1px 0;
        }
        .bracket-match .team.winner { color: var(--gold); font-weight: 800; }

        /* ---- Hero header ---- */
        .hero {
            position: relative; border-radius: 20px; overflow: hidden;
            padding: clamp(20px, 4vw, 34px) clamp(18px, 4vw, 34px);
            background:
                radial-gradient(600px 240px at 88% -20%, #E7C24A22 0%, transparent 60%),
                linear-gradient(150deg, #17472e 0%, #0c2016 100%);
            border: 1px solid var(--line-strong);
            box-shadow: var(--shadow); margin-bottom: 1.4rem;
        }
        .hero h1 { margin: 0; color: var(--ink); }
        .hero .hero-sub { color: var(--ink-soft); margin-top: 6px; font-size: clamp(.85rem, 2.4vw, 1rem); }
        .hero .hero-pill {
            display: inline-flex; align-items: center; gap: 6px; margin-top: 14px;
            background: #0a1f1699; border: 1px solid var(--line-strong); color: var(--gold);
            font-weight: 700; font-size: 0.78rem; padding: 5px 12px; border-radius: 999px;
        }

        /* ---- Streamlit buttons (used by bracket picks) ---- */
        .stButton > button {
            border-radius: 10px; border: 1px solid var(--line);
            background: linear-gradient(160deg, #16382550, #0e241850);
            color: var(--ink-soft); font-weight: 600; transition: all .12s ease;
            white-space: nowrap; overflow: hidden; text-overflow: ellipsis;
        }
        .stButton > button:hover { border-color: var(--line-strong); color: var(--ink); }
        .stButton > button[kind="primary"] {
            background: linear-gradient(160deg, var(--gold), var(--gold-deep));
            color: #0a1f16; border-color: var(--gold); font-weight: 800;
        }

        /* ---- Sidebar polish ---- */
        [data-testid="stSidebar"] {
            background: linear-gradient(180deg, #0e2418 0%, #0a1f16 100%);
            border-right: 1px solid var(--line);
        }

        /* ---- Tables ---- */
        [data-testid="stDataFrame"] { border-radius: 12px; overflow: hidden; }

        /* =====================================================================
           RESPONSIVE — Streamlit column rows are fixed by default; make them
           wrap so KPI/standings/chart rows stack instead of squishing on phones.
           ===================================================================== */
        @media (max-width: 900px) {
            .block-container { padding-left: 1rem; padding-right: 1rem; padding-top: 1.4rem; }
            [data-testid="stHorizontalBlock"] { flex-wrap: wrap !important; gap: 0.6rem !important; }
            /* two-up layout on tablets/phones */
            [data-testid="stHorizontalBlock"] > [data-testid="stColumn"] {
                flex: 1 1 calc(50% - 0.6rem) !important;
                min-width: calc(50% - 0.6rem) !important;
            }
        }
        @media (max-width: 560px) {
            /* single column on small phones for stat cards & standings */
            [data-testid="stHorizontalBlock"] > [data-testid="stColumn"] {
                flex: 1 1 100% !important; min-width: 100% !important;
            }
            .match-row { flex-wrap: wrap; }
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


def hero_header(title: str, subtitle: str, pill: str | None = None) -> None:
    """Render a branded hero banner at the top of a page.

    Args:
        title: Main heading text (may include an emoji).
        subtitle: One-line supporting text under the title.
        pill: Optional small status pill (e.g. a live-data note).
    """
    pill_html = f'<div class="hero-pill">{pill}</div>' if pill else ""
    st.markdown(
        f"""
        <div class="hero">
            <h1>{title}</h1>
            <div class="hero-sub">{subtitle}</div>
            {pill_html}
        </div>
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
