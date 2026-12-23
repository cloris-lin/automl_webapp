"""Linked ECharts graph, evidence panel and per-session retrieval."""

import os
import re
from html import escape

import streamlit as st

from .graph import COLORS, case_key, make_graph, option, threshold_from
from .retrieval import ask, local_explanation
from .scenario import controls


def _prompt(q=None):
    st.session_state.graph_prompt = q or st.session_state.get("graph_input", "")


def _pick_node():
    state = st.session_state
    event = state.get("evidence_graph", {})
    groups = event.get("selection", {}).get("selected", [])
    keys = state.get("node_index", [])
    for group in groups:
        if group.get("data_type") == "edge":
            continue
        for idx in group["data_indices"]:
            if 0 <= idx < len(keys):
                key = keys[idx]
                state.graph_focus = key
                if key.startswith("model:"):
                    state.map_model = key[6:]
                elif key.startswith("out:"):
                    state.map_outcome = key[4:]
                state.graph_requested = None
                return


def _reset_graph():
    for k in (
        "scenario",
        "map_label",
        "graph_focus",
        "graph_prompt",
        "graph_requested",
        "map_outcome",
        "map_threshold",
        "map_model",
        "map_feature",
        "map_cluster",
        "map_tolerance",
        "graph_history",
    ):
        st.session_state.pop(k, None)


def _setup_prompt(q, task, report):
    state = st.session_state
    if not q:
        return
    state.graph_requested = case_key(q)
    if re.search(r"best model|top model|which model|哪.*模型|最佳模型", q, re.I):
        state.map_model = report.ranking().index[0]
    for model in report.results:
        if model.casefold() in q.casefold():
            state.map_model = model
    if (
        re.search(r"this (row|case)|這筆|這一筆|該筆", q, re.I)
        and state.get("graph_focus", "").startswith("row:")
        and state.graph_requested is None
    ):
        state.graph_requested = int(state.graph_focus[4:])
    if task == "Classification":
        percent = threshold_from(q)
        if (
            percent is not None
            and report.results[state.get("map_model", report.ranking().index[0])].probabilities
            is not None
        ):
            state.map_threshold = percent
        if percent is None and re.search("false alarm|誤報|多檢|false positive", q, re.I):
            state.map_outcome = "False alarm"
        elif percent is not None or re.search("miss|highest|worst|漏判|最高|which group", q, re.I):
            state.map_outcome = "Missed"
    elif re.search("highest|worst|最高|which group", q, re.I):
        state.map_outcome = "Outside" if task == "Regression" else "Selected"


def _chat_panel(graph, focus, context, question, answer, probabilities):
    history = st.session_state.setdefault("graph_history", [])
    model = os.getenv("AUTOML_OLLAMA_MODEL", "").strip()
    enabled = bool(model and "cloud" not in model.lower())
    if question:
        explanation = local_explanation(question, answer, context)
        history.append(
            (question, answer, explanation, [n.fact for n in context], st.session_state.scenario)
        )
        del history[:-8]
    st.html('<div class="am-title">Ask this run</div>')
    if history:
        q, reply, extra, sources, scenario = history[-1]
        if scenario != st.session_state.scenario:
            st.caption("Previous settings · submit again for the current graph.")
        with st.chat_message("user"):
            st.text(q)
        with st.chat_message("assistant"):
            st.text(reply)
            if extra:
                st.caption("Local model explanation")
                st.text(extra)
            elif enabled:
                st.caption("Local explanation unavailable. Showing computed evidence.")
        with st.expander(f"Evidence · {len(sources)} nodes"):
            for text in sources:
                st.text(text)
    else:
        st.caption("Select a node or ask a question in English or Chinese.")
    node = graph.nodes[focus]
    st.html(f'<div class="node-proof"><b>{escape(node.label)}</b><p>{escape(node.fact)}</p></div>')
    if not history:
        st.button(
            "Which group has the highest rate?",
            key="q_group",
            on_click=_prompt,
            args=("Which group has the highest rate?",),
            width="stretch",
        )
        if probabilities:
            st.button(
                "What if we lower it to 30%?",
                key="q_cut",
                on_click=_prompt,
                args=("What if we lower the threshold to 30%?",),
                width="stretch",
            )
        st.button(
            "Show an example row",
            key="q_case",
            on_click=_prompt,
            args=("Show an example row",),
            width="stretch",
        )
    st.chat_input("Ask about this run…", key="graph_input", max_chars=360, on_submit=_prompt)
    if len(history) > 1:
        with st.expander("Earlier answers"):
            for q, reply, _, _, _ in reversed(history[:-1]):
                st.text(q)
                st.text(reply)
    st.caption(
        "Ollama configured · computed facts shown first"
        if enabled
        else "Local retrieval · DuckDB facts · No API key"
    )


@st.fragment
def graph_view(features, report):
    ss = st.session_state
    task = report.task
    q = ss.pop("graph_prompt", "")
    _setup_prompt(q, task, report)
    scenario, outcome_column = controls(features, report, graph=True)
    name, feature = scenario.name, scenario.feature
    positive, cut = scenario.positive, scenario.cut
    item = report.results[name]
    if task == "Classification":
        choices = ["Missed", "False alarm", "Correct"]
        if len(item.detail) > 2:
            choices.append("Other error")
    elif task == "Regression":
        choices = ["Outside", "Within"]
    else:
        choices = ["Selected", "Other"]
    requested = ss.get("graph_requested")
    if requested is not None and requested - 1 not in item.outcomes.index:
        requested = None
    desired = ss.get("map_outcome", choices[0])
    if desired not in choices:
        desired = choices[0]
    graph, audit, outcome = make_graph(
        features, report, name, feature, cut, positive, desired, requested
    )
    if outcome != desired:
        ss.map_outcome = outcome
    outcome_column.selectbox("Trace outcome", choices, key="map_outcome", on_change=_forget_case)
    fallback = "out:" + outcome
    focus = ss.get("graph_focus", fallback)
    if focus not in graph.nodes or (focus.startswith("out:") and focus != fallback):
        focus = fallback
    answer = None
    if q:
        focus, answer = ask(q, graph, audit, focus, task, cut, name, requested)
    ss.graph_focus = focus
    context = graph.context(focus)
    if q and audit.curve is not None and focus == "out:Missed" and threshold_from(q) is not None:
        if "out:False alarm" in graph.nodes:
            context.append(graph.nodes["out:False alarm"])
    ss.node_index = list(graph.nodes)
    canvas, explain = st.columns([2.1, 1], gap="small")
    with canvas:
        with st.container(key="run_map"):
            st.html(
                f'<div class="map-title">Prediction graph <span>{len(graph.nodes)} nodes &nbsp; / &nbsp; {len(graph.edges)} links</span></div>'
            )
            st.echarts_chart(
                option(graph, focus, context),
                height=415,
                key="evidence_graph",
                theme=None,
                renderer="svg",
                on_select=_pick_node,
                alt="Draggable network of data, fitted models, outcomes, groups and example rows.",
            )
            legend = "".join(
                f'<span style="color:{color}">● &nbsp;{kind}</span>'
                for kind, color in COLORS.items()
            )
            st.html(f'<div class="map-legend">{legend}</div>')
        st.caption(
            "Scroll to zoom · Drag to pan · Click a node to trace evidence. Up to four groups and two example rows per group."
        )
    with explain, st.container(border=True, key="inspector"):
        _chat_panel(graph, focus, context, q, answer, item.probabilities is not None)
    if task == "Classification":
        st.html(
            f'<div class="am-note">Class in focus · {escape(str(positive))}. Change the class in Inspect. The fitted model stays unchanged.</div>'
        )
    with st.expander("Evidence rows and query"):
        table = audit.rows[audit.rows.Outcome == outcome]
        if focus.startswith("group:"):
            table = table[table.Segment == focus[6:]]
        if focus.startswith("row:"):
            table = table[table["Clean row"] == int(focus[4:])]
        st.dataframe(table, hide_index=True)
        st.code(audit.sql, language="sql")
    st.button("Reset graph and chat", on_click=_reset_graph, key="reset_map")


def _forget_case():
    st.session_state.graph_requested = None
    st.session_state.pop("graph_focus", None)
