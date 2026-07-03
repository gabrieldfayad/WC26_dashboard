"""Entry point for the Copa 2026 Analytics Streamlit app.

Usage:
    streamlit run app/main.py
"""

from __future__ import annotations

import sys
from pathlib import Path

import streamlit as st

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

st.set_page_config(
    layout="wide",
    page_title="Copa 2026 Analytics",
    page_icon="⚽",
    initial_sidebar_state="auto",  # expands on desktop, collapses on mobile
)

from app.components.style import inject_global_css  # noqa: E402

inject_global_css()

with st.sidebar:
    st.markdown(
        """
        <div style="text-align:center; padding: 8px 0 4px 0;">
            <div style="font-size:2.6rem; line-height:1;">🏆</div>
            <div style="font-weight:800; font-size:1.15rem; color:#F5F1E6; margin-top:4px;">
                Copa 2026 Analytics
            </div>
            <div style="color:#a9c9b3; font-size:0.8rem; margin-top:2px;">
                Dashboard + Preditor · FIFA World Cup 2026
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )
    st.divider()

pages = [
    st.Page("pages/overview.py", title="Visão Geral", icon="🏠", default=True),
    st.Page("pages/calendar.py", title="Calendário", icon="📅"),
    st.Page("pages/team_analysis.py", title="Análise por Seleção", icon="🌎"),
    st.Page("pages/predictor.py", title="Preditor", icon="🔮"),
]

navigation = st.navigation(pages)
navigation.run()
