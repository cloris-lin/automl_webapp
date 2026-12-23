"""Interactive plots and a compact, numeric comparison table."""

from html import escape

import numpy as np
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

TEAL = "#00766A"
INK = "#142F3B"
PALETTE = ["#ECF6F4", "#9ED9CB", "#359787", "#006356"]


def title(text, note=""):
    st.html(f'<div class="am-title">{escape(text)}</div><div class="am-note">{escape(note)}</div>')


def chart(fig, key, height=290):
    fig.update_layout(
        template="plotly_white",
        font=dict(color=INK, size=13),
        height=height,
        margin=dict(l=8, t=18, r=14, b=10),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
    )
    fig.update_xaxes(automargin=True, gridcolor="#EDF2F3", zeroline=False)
    fig.update_yaxes(automargin=True, gridcolor="#EDF2F3", zeroline=False)
    st.plotly_chart(fig, key=key, theme=None, config={"displayModeBar": False, "scrollZoom": False})


def number(value):
    if not np.isfinite(value):
        return "—"
    if value and (abs(value) < 0.001 or abs(value) >= 10000):
        return f"{value:.3g}"
    return f"{value:.3f}"


def leaderboard(scores, task):
    # Fixed [0,1] scale for F1. Negative silhouettes start at -1. Error bars use observed max.
    reverse = task == "Regression"
    primary = scores.columns[0]
    ceiling = (scores[primary].max() or 1) if reverse else 1
    floor = -1 if task == "Clustering" else 0
    headers = ["Model", primary + (" ↓" if reverse else " ↑"), *scores.columns[1:]]
    heading = "".join(f"<th>{escape(col)}</th>" for col in headers)
    rows = []
    for name, values in scores.iterrows():
        key = values.iloc[0]
        size = 100 * (key - floor) / (ceiling - floor)
        other = "".join(
            f'<td data-metric="{escape(metric)}">{number(x)}</td>'
            for metric, x in values.iloc[1:].items()
        )
        rows.append(
            f'<tr><td>{escape(name)}</td><td class="am-score" data-metric="{escape(headers[1])}"><div class="am-rail">'
            f'<div class="am-bar" aria-hidden="true"><div style="width:{size:.2f}%"></div></div>'
            f"<span>{number(key)}</span></div></td>{other}</tr>"
        )
    st.html(
        f'<div class="am-table"><table aria-label="Model scores"><thead><tr>{heading}</tr></thead>'
        f"<tbody>{''.join(rows)}</tbody></table></div>"
    )


def diagnostic(task, detail):
    if task == "Classification":
        title("Confusion matrix", "Rows show actual labels. Columns show predictions.")
        compact = len(detail) <= 12
        fig = px.imshow(
            detail.to_numpy(),
            x=detail.columns.astype(str),
            y=detail.index.astype(str),
            color_continuous_scale=PALETTE,
            aspect="auto",
            text_auto=True if compact else False,
            labels={"x": "Predicted", "y": "Actual", "color": "Rows"},
        )
        fig.update_layout(coloraxis_showscale=False)
        fig.update_xaxes(type="category", showgrid=False)
        fig.update_yaxes(type="category", showgrid=False)
        fig.update_traces(xgap=3, ygap=3, textfont_size=16 if compact else 10)
    elif task == "Regression":
        title("Observed vs. predicted", "Points on the diagonal are exact predictions.")
        fig = px.scatter(
            detail, x="Observed", y="Predicted", opacity=0.68, color_discrete_sequence=[TEAL]
        )
        low, high = detail.min().min(), detail.max().max()
        fig.add_shape(
            type="line", x0=low, x1=high, y0=low, y1=high, line=dict(color="#677B90", dash="dot")
        )
    else:
        title("Cluster sizes", "Counts refer to the rows remaining after cleaning.")
        counts = detail.Cluster.value_counts().sort_index()
        fig = go.Figure(
            go.Bar(x=counts.index, y=counts.values, text=counts.values, marker_color=TEAL)
        )
        fig.update_xaxes(type="category", title="Cluster")
        fig.update_yaxes(title="Rows")
    chart(fig, "diagnostic", 250 if len(detail) <= 5 else 315)


def explore(df):
    title("Distribution")
    field = st.selectbox("Column", df.columns, label_visibility="collapsed")
    values = df[field].dropna()
    if values.empty:
        st.info("There are no observed values in this column.")
    elif values.nunique() < 40 or not np.issubdtype(values.dtype, np.number):
        counts = values.value_counts().head(30)
        fig = go.Figure(go.Bar(x=counts.index.astype(str), y=counts.values, marker_color=TEAL))
        fig.update_xaxes(title=field, type="category")
        fig.update_yaxes(title="Rows")
        chart(fig, "frequency")
        if values.nunique() > 30:
            st.caption("Showing the 30 most frequent values.")
    else:
        chart(px.histogram(df, x=field, nbins=35, color_discrete_sequence=[TEAL]), "histogram")
    numbers = df.select_dtypes(include="number")
    if numbers.shape[1] < 2:
        st.info("Scatter plots and correlations require two numeric columns.")
        return
    title("Relationships")
    left, right = st.columns(2)
    x = left.selectbox("X axis", numbers.columns)
    y = right.selectbox("Y axis", [c for c in numbers if c != x])
    chart(px.scatter(df.head(5000), x=x, y=y, opacity=0.6, color_discrete_sequence=[TEAL]), "xy")
    if len(df) > 5000:
        st.caption("Scatter plot shows the first 5,000 rows.")
    title("Pearson correlation", "Blank cells indicate undefined correlations.")
    fields = st.multiselect(
        "Numeric columns", numbers.columns, default=list(numbers.columns[:8]), max_selections=15
    )
    if len(fields) >= 2:
        chart(
            px.imshow(
                numbers[fields].corr(),
                text_auto=".2f",
                aspect="auto",
                zmin=-1,
                zmax=1,
                color_continuous_scale=["#A34B32", "#F7F8F8", TEAL],
            ),
            "corr",
            height=max(310, len(fields) * 45),
        )
