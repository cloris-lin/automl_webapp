"""DuckDB queries over frozen model outputs. Uploaded identifiers never enter SQL."""

from dataclasses import dataclass

import duckdb
import pandas as pd

GROUP_SQL = """
SELECT segment,
       count(*) AS n,
       count(*) FILTER (WHERE eligible) AS eligible,
       count(*) FILTER (WHERE focus) AS flagged,
       count(*) FILTER (WHERE extra) AS extra,
       count(*) FILTER (WHERE selected) AS selected,
       round(100.0 * count(*) FILTER (WHERE focus) /
             nullif(count(*) FILTER (WHERE eligible), 0), 2) AS rate
FROM decisions
GROUP BY GROUPING SETS ((segment), ())
ORDER BY rate DESC NULLS LAST, n DESC, segment
"""
DECISIONS = {
    "Classification": """
SELECT *, actual_positive AS eligible,
       actual_positive AND NOT selected AS focus,
       NOT actual_positive AND selected AS extra
FROM (
    SELECT *, coalesce(probability >= $cut, model_positive) AS selected
    FROM scored
)
""",
    "Regression": """
SELECT *, true AS eligible, abs_error > $cut AS focus,
       false AS extra, abs_error <= $cut AS selected
FROM scored
""",
    "Clustering": """
SELECT *, true AS eligible, cluster_id = $cut AS focus,
       false AS extra, cluster_id = $cut AS selected
FROM scored
""",
}
CURVE_SQL = """
SELECT threshold,
       count(*) FILTER (WHERE actual_positive AND probability < threshold / 100.0) AS missed,
       count(*) FILTER (WHERE NOT actual_positive AND probability >= threshold / 100.0) AS extra
FROM scored CROSS JOIN range(0, 101) AS levels(threshold)
GROUP BY threshold ORDER BY threshold
"""


@dataclass
class Analysis:
    groups: pd.DataFrame
    total: pd.Series
    rows: pd.DataFrame
    curve: pd.DataFrame | None
    sql: str


def segments(values):
    """Preserve ties in numeric bins and give missing values their own segment."""
    missing = values.isna()
    if pd.api.types.is_numeric_dtype(values) and values.nunique() > 8:
        labels = pd.qcut(values, 4, duplicates="drop").astype("string")
    else:
        labels = values.astype("string")
        if labels.nunique() > 10:
            keep = labels.value_counts().index[:9]
            rest = "Other values"
            while rest in set(labels.dropna()):
                rest += " *"
            labels = labels.where(labels.isin(keep), rest)
    blank = "Missing"
    while blank in set(labels.dropna()):
        blank += " *"
    return labels.mask(missing, blank).fillna(blank)


def output_rows(frame, item):
    """The clean-row key is one-based. Slots refer to the full cleaned table."""
    idx = item.outcomes.index
    selected = frame.iloc[idx].copy()
    selected.index = idx
    selected = selected.add_prefix("input.")
    rows = pd.concat([item.outcomes, selected], axis=1)
    rows.insert(0, "Clean row", idx + 1)
    return rows.reset_index(drop=True)


def analyze(frame, item, task, feature, cut, positive=None):
    rows = output_rows(frame, item)
    labels = segments(rows["input." + feature])
    scored = pd.DataFrame({"slot": range(len(rows)), "segment": labels})
    if task == "Classification":
        if positive not in set(rows["Actual"]):
            raise ValueError("Select a class present in the holdout.")
        scored["actual_positive"] = rows["Actual"].eq(positive)
        scored["model_positive"] = rows["Prediction"].eq(positive)
        if item.probabilities is None:
            scored["probability"] = float("nan")
        else:
            scored["probability"] = item.probabilities[positive].to_numpy()
            rows["Probability"] = scored["probability"]
    elif task == "Regression":
        scored["abs_error"] = (rows["Prediction"] - rows["Actual"]).abs()
        rows["Absolute error"] = scored["abs_error"]
    else:
        scored["cluster_id"] = rows["Cluster"]

    # Each fragment invocation owns its connection. There is no shared global dataset.
    query = "WITH decisions AS (" + DECISIONS[task] + ")\n" + GROUP_SQL
    with duckdb.connect(
        ":memory:",
        config={
            "enable_external_access": "false",
            "autoinstall_known_extensions": "false",
            "autoload_known_extensions": "false",
            "threads": 2,
            "memory_limit": "256MB",
        },
    ) as db:
        db.register("scored", scored)
        summary = db.sql(query, params={"cut": cut}).df()
        decisions = db.sql(DECISIONS[task] + " ORDER BY slot", params={"cut": cut}).df()
        curve = db.sql(CURVE_SQL).df() if item.probabilities is not None else None
    if task == "Classification":
        outcome = pd.Series("Correct", index=rows.index)
        outcome.loc[decisions.focus] = "Missed"
        outcome.loc[decisions.extra] = "False alarm"
        if item.probabilities is not None:
            rows["Scenario prediction"] = decisions.selected.map(
                {True: positive, False: next(x for x in item.probabilities if x != positive)}
            )
        else:
            outcome.loc[(rows.Actual != rows.Prediction) & ~decisions.focus & ~decisions.extra] = (
                "Other error"
            )
        rows["Class in focus"] = positive
    elif task == "Regression":
        outcome = decisions.focus.map({True: "Outside", False: "Within"})
    else:
        outcome = decisions.focus.map({True: "Selected", False: "Other"})
    rows.insert(1, "Outcome", outcome)
    rows.insert(2, "Segment", labels.astype(str))
    # Place simulated decisions before original predictions and wide input columns.
    front = [
        "Clean row",
        "Outcome",
        "Segment",
        "Actual",
        "Scenario prediction",
        "Probability",
        "Class in focus",
        "Prediction",
        "Absolute error",
        "Cluster",
    ]
    rows = rows[[c for c in front if c in rows] + [c for c in rows if c not in front]]
    total = summary[summary.segment.isna()].iloc[0]
    groups = summary[summary.segment.notna()].reset_index(drop=True)
    return Analysis(groups, total, rows, curve, query)


def parquet_bytes(rows):
    return rows.to_parquet(index=False, compression="zstd", engine="pyarrow")
