"""Reusable metric-card helpers for the dashboard's top-level KPI rows."""

from __future__ import annotations

import streamlit as st


def render_metric_row(metrics: list[tuple[str, str, str | None]]) -> None:
    """Render a row of ``st.metric`` cards, one column per metric.

    Args:
        metrics: List of ``(label, value, delta)`` tuples. ``delta`` may be
            ``None`` when there's nothing to compare against.
    """
    columns = st.columns(len(metrics))
    for col, (label, value, delta) in zip(columns, metrics, strict=True):
        with col:
            st.metric(label=label, value=value, delta=delta)
