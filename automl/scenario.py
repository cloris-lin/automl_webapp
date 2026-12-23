"""Keep the same model and decision settings across Graph and Inspect."""

from dataclasses import dataclass

import streamlit as st


@dataclass(frozen=True)
class Scenario:
    name: str
    feature: str
    cut: float | int
    positive: object = None


def _choose(column, label, options, key, previous=None):
    state = st.session_state
    if state.get(key) not in options:
        state[key] = previous if previous in options else options[0]
    return column.selectbox(label, options, key=key)


def controls(features, report, graph=False):
    state = st.session_state
    last = state.get("scenario")
    with st.container(key="scenario"):
        cols = st.columns([1.13, 1, 1, 0.96], gap="small")
    name = _choose(
        cols[0], "Model", report.ranking().index.tolist(), "map_model", last.name if last else None
    )
    feature = _choose(
        cols[1], "Group by", list(features), "map_feature", last.feature if last else None
    )
    item = report.results[name]
    positive = None
    with cols[3] if graph else cols[2]:
        if report.task == "Classification":
            classes = item.detail.index.tolist()[::-1]
            previous = last.positive if last else None
            if graph and item.probabilities is not None:
                positive = previous if previous in classes else classes[0]
            else:
                positive = _choose(st, "Class to catch", classes, "map_label", previous)
            if item.probabilities is not None:
                state.setdefault("map_threshold", round(last.cut * 100) if last else 50)
                cut = (
                    cols[3].slider("Flag at or above", 0, 100, format="%d%%", key="map_threshold")
                    / 100
                )
            else:
                cut = 0
                if not graph:
                    cols[3].caption(
                        "Using the model’s predicted labels. A slider requires binary probabilities."
                    )
        elif report.task == "Regression":
            default = max(1e-9, item.scores["MAE"])
            state.setdefault("map_tolerance", last.cut if last else default)
            cut = st.number_input(
                "Error tolerance",
                min_value=0.0,
                value=None,
                format="%.5g",
                step=default / 10,
                key="map_tolerance",
            )
            if cut is None:
                st.info("Enter a nonnegative tolerance.")
                st.stop()
            if not graph:
                cols[3].caption("Errors use the same unit as the target column.")
        else:
            ids = sorted(item.outcomes.Cluster.unique())
            cut = int(_choose(st, "Cluster", ids, "map_cluster", last.cut if last else None))
            if not graph:
                cols[3].caption("Cluster IDs are specific to the selected model.")
    scenario = Scenario(name, feature, cut, positive)
    state.scenario = scenario
    return scenario, cols[2]
