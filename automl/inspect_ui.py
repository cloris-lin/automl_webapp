"""Interactive DuckDB diagnostics with no refitting on slider or chart changes."""

from html import escape

import plotly.graph_objects as go
import streamlit as st

from .analysis import CURVE_SQL, analyze, parquet_bytes
from .charts import TEAL, chart, number, title
from .scenario import controls

ORANGE = "#C5662F"


def _metrics(values):
    st.html(
        '<div class="inspect-metrics">'
        + "".join(
            f"<div><span>{escape(label)}</span><strong>{escape(str(value))}</strong></div>"
            for label, value in values
        )
        + "</div>"
    )


def _curve(table, threshold):
    title("Threshold trade-off", "All holdout rows · lower thresholds flag more cases")
    fig = go.Figure()
    for col, name, color in [("missed", "Missed", ORANGE), ("extra", "False alarms", TEAL)]:
        fig.add_scatter(
            x=table.threshold,
            y=table[col],
            name=name,
            line=dict(color=color, width=2.5),
            mode="lines",
            hovertemplate="%{x}% · %{y} rows<extra>" + name + "</extra>",
        )
        fig.add_scatter(
            x=[threshold],
            y=[table[col].iloc[threshold]],
            mode="markers",
            marker=dict(color=color, size=10, line=dict(width=2, color="white")),
            showlegend=False,
            hoverinfo="skip",
        )
    fig.add_vline(x=threshold, line_width=1, line_dash="dot", line_color="#476675")
    fig.update_xaxes(ticksuffix="%", range=[0, 100])
    fig.update_yaxes(rangemode="tozero")
    fig.update_layout(legend=dict(orientation="h", y=-0.20, x=0), hovermode="x unified")
    chart(fig, "threshold_curve", 225)


def _group_plot(groups, metric, key):
    title(metric, "Click a bar to inspect its rows. Labels show count / eligible rows.")
    labels = [
        f"{r.flagged} / {r.eligible}" if r.eligible else "No positives" for r in groups.itertuples()
    ]
    fig = go.Figure(
        go.Bar(
            x=groups.rate.fillna(0),
            y=groups.segment,
            text=labels,
            orientation="h",
            cliponaxis=False,
            textposition="outside",
            marker_color=TEAL,
            hovertemplate="%{y} · %{x:.1f}%<extra></extra>",
            selected=dict(marker=dict(color="#064844")),
            unselected=dict(marker=dict(opacity=0.45)),
        )
    )
    fig.update_layout(
        template="plotly_white",
        height=max(225, 40 * len(groups) + 40),
        bargap=0.4,
        margin=dict(t=10, l=5, r=76, b=20),
        font=dict(size=13, color="#1F4148"),
        clickmode="event+select",
        plot_bgcolor="rgba(0,0,0,0)",
        paper_bgcolor="rgba(0,0,0,0)",
    )
    fig.update_xaxes(
        ticksuffix="%",
        range=[0, min(100, max(5, groups.rate.fillna(0).max() * 1.2))],
        gridcolor="#EDF2F3",
        zeroline=False,
    )
    fig.update_yaxes(type="category", autorange="reversed", automargin=True)
    evt = st.plotly_chart(
        fig,
        key=key,
        theme=None,
        on_select="rerun",
        selection_mode="points",
        config={"displayModeBar": False, "scrollZoom": False},
    )
    return [groups.segment.iloc[i] for i in evt.selection.point_indices if 0 <= i < len(groups)]


@st.fragment
def inspect_models(features, report):
    task = report.task
    classification = task == "Classification"
    n = report.n_test or report.n_train
    scope = "holdout" if report.n_test else "fitted"
    charts_title = {
        "Classification": "Which cases would we miss?",
        "Regression": "Which predictions exceed tolerance?",
        "Clustering": "Where does this cluster occur?",
    }
    st.html(
        f'<div class="inspect-label"><span>{charts_title[task]}</span>'
        f"<small>DuckDB &nbsp; · &nbsp; {n:,} {scope} rows</small></div>"
    )
    scenario, _ = controls(features, report)
    name, feature = scenario.name, scenario.feature
    positive, cut = scenario.positive, scenario.cut
    item = report.results[name]
    audit = analyze(features, item, task, feature, cut, positive)
    total = audit.total
    rate = float(total.rate)
    if classification:
        vals = [
            ("Missed", f"{total.flagged} of {total.eligible}"),
            ("False alarms", int(total.extra)),
            ("Flagged for review", int(total.selected)),
            ("Recall", f"{100 * (total.eligible - total.flagged) / total.eligible:.1f}%"),
        ]
        metric = "Miss rate by group"
        options = ["Missed", "False alarms", "All errors", "All rows"]
    elif task == "Regression":
        vals = [
            ("Outside tolerance", int(total.flagged)),
            ("Within tolerance", int(total.selected)),
            ("Outside rate", f"{rate:.1f}%"),
            ("Mean absolute error", number(item.scores["MAE"])),
        ]
        metric = "Outside tolerance by group"
        options = ["Outside", "Within", "All rows"]
    else:
        vals = [
            ("Cluster", cut),
            ("Members", int(total.flagged)),
            ("Share", f"{rate:.1f}%"),
            ("Silhouette", number(item.scores["Silhouette"])),
        ]
        metric = "Cluster share by group"
        options = ["Selected", "Other", "All rows"]
    _metrics(vals)
    left, right = st.columns(2, gap="medium")
    context = f"{task}_{name}_{feature}_{cut}_{positive}_{st.session_state.get('chart_reset', 0)}"
    with left, st.container(border=True):
        selected = _group_plot(audit.groups, metric, "slice_" + context)
    with right, st.container(border=True):
        if audit.curve is not None:
            _curve(audit.curve, round(cut * 100))
        else:
            title("Group counts", "The rate uses eligible rows in each group.")
            grouped = audit.groups[["segment", "eligible", "flagged", "rate"]].copy()
            grouped.columns = ["Group", "Eligible", "Count", "Rate (%)"]
            st.dataframe(grouped, hide_index=True, height=225)
    if selected:
        note, clear = st.columns([4, 1], vertical_alignment="center")
        note.text("Selected: " + ", ".join(map(str, selected)))
        if clear.button("Clear selection", key="clear_slice"):
            st.session_state.chart_reset = st.session_state.get("chart_reset", 0) + 1
            st.rerun(scope="fragment")
    rows = audit.rows
    if selected:
        rows = rows[rows.Segment.isin(selected)]
    choose, save = st.columns([3, 1], vertical_alignment="bottom")
    which = choose.selectbox("Rows to inspect", options, key="row_filter")
    if which == "All errors":
        rows = rows[rows.Outcome != "Correct"]
    elif which != "All rows":
        rows = rows[rows.Outcome == ("False alarm" if which == "False alarms" else which)]
    if audit.curve is not None:
        rows = rows.assign(Threshold=cut)
    elif task == "Regression":
        rows = rows.assign(Tolerance=cut)
    elif task == "Clustering":
        rows = rows.assign(Focus_cluster=cut)
    save.download_button(
        f"Parquet · {len(rows):,} {'row' if len(rows) == 1 else 'rows'}",
        parquet_bytes(rows),
        "inspection.parquet",
        mime="application/vnd.apache.parquet",
        width="stretch",
        on_click="ignore",
        disabled=rows.empty,
        icon=":material/download:",
    )
    if rows.empty:
        st.info("No matching rows. Choose another filter or inspect all rows.")
    else:
        st.dataframe(rows, hide_index=True, height=min(300, 38 * len(rows) + 44))
    st.caption(
        "Clean row is one-based. This analysis leaves the trained model and its original scores unchanged."
    )
    with st.expander("View DuckDB SQL"):
        st.caption(
            "The query runs on this session’s prediction rows. The cut parameter is bound separately."
        )
        st.code(audit.sql, language="sql")
        if audit.curve is not None:
            st.code(CURVE_SQL, language="sql")
