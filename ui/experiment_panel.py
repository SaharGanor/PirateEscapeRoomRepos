"""Shared rendering for a saved ``ExperimentResult`` in the Research Lab."""

from __future__ import annotations

import streamlit as st

from experiments.experiment_runner import ExperimentResult
from visualization.charts import line_chart
from visualization.theme import card


def render_experiment_result(result: ExperimentResult) -> None:
    card(
        f"<b>{result.name}</b><br>"
        f"<span class='pte-status-line'>experiment id: {result.experiment_id}</span><br>"
        f"<span class='pte-status-line'>seed: {result.seed} · timestamp: {result.timestamp}</span>"
    )

    with st.expander("Configuration used for this run"):
        st.json(result.config)

    st.markdown("**Summary metrics (measured, not assumed)**")
    st.json(result.summary_metrics)

    plotted_any = False
    for key, series in result.raw_metrics.items():
        if isinstance(series, list) and series and isinstance(series[0], (int, float)):
            st.plotly_chart(
                line_chart(range(len(series)), {key: series}, f"{key} over training", "Step / Episode", key),
                use_container_width=True,
            )
            plotted_any = True
    if not plotted_any and isinstance(result.raw_metrics, dict):
        for outer_key, inner in result.raw_metrics.items():
            if isinstance(inner, dict):
                for key, series in inner.items():
                    if isinstance(series, list) and series and isinstance(series[0], (int, float)):
                        st.plotly_chart(
                            line_chart(range(len(series)), {f"{outer_key} -- {key}": series},
                                       f"{outer_key}: {key}", "Step / Episode", key),
                            use_container_width=True,
                        )

    st.markdown("**Conclusion (derived from the measured summary metrics above):**")
    st.info(result.conclusion)
