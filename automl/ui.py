"""Streamlit presentation and per-session result invalidation."""

import json
from dataclasses import asdict
from hashlib import sha256
from html import escape
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path
from platform import python_version

import streamlit as st

from . import charts
from .analysis import output_rows, parquet_bytes
from .data import TARGETS, clean, describe, example, read_csv, read_parquet
from .experiment import PRIMARY, export_model, run
from .graph_ui import _reset_graph, graph_view
from .inspect_ui import inspect_models
from .models import BOOSTERS, SAMPLERS, SEED, Plan, available

LABELS = {
    "Classification": "Machining quality",
    "Regression": "Surface roughness",
    "Clustering": "Machining conditions",
}
DESCRIPTIONS = {
    "Classification": "Predict which parts need a second inspection.",
    "Regression": "Estimate surface roughness in micrometres.",
    "Clustering": "Group runs by material and operating conditions.",
}


def source(task):
    choice = st.selectbox("Dataset", ["Machining sample", "Upload CSV or Parquet"], key="source")
    if choice == "Machining sample":
        return example(task), None, "sample"
    upload = st.file_uploader("UTF-8 CSV or Parquet", type=["csv", "parquet"], key="csv")
    if upload is None:
        st.session_state.pop("active", None)
        st.info("Choose a CSV or Parquet file to begin.")
        st.stop()
    raw = upload.getvalue()
    is_parquet = upload.name.lower().endswith(".parquet")
    loader = read_parquet if is_parquet else read_csv
    return loader(raw), upload.name, sha256(raw).hexdigest()


def parameters(task, names):
    kwargs = {}
    if task != "Clustering":
        kwargs["test_percent"] = st.slider("Holdout (%)", 10, 90, 20, step=5)
    if task == "Classification":
        kwargs["sampler"] = st.selectbox("Class balancing", SAMPLERS)
    if st.checkbox("Use PCA", key=f"pca_{task}"):
        kwargs["components"] = st.number_input("Components", 1, 150, 2)
    if "Logistic regression" in names:
        kwargs["iterations"] = st.number_input("Max iterations", 100, 5000, 1000)
    for model, param, default in (
        ("Random forest", "forest_trees", 120),
        ("XGBoost", "xgb_trees", 100),
        ("CatBoost", "cat_trees", 100),
    ):
        if model in names:
            kwargs[param] = st.number_input(f"{model} trees", 10, 1000, default, key=param)
    if "KNN" in names:
        kwargs["neighbors"] = st.number_input("Neighbors", 1, 100, 5)
    if "SVM" in names:
        kwargs["kernel"] = st.selectbox("Kernel", ["rbf", "linear", "poly", "sigmoid"])
        kwargs["penalty"] = st.number_input("C", 0.1, 100.0, 1.0)
    if task == "Clustering":
        kwargs["clusters"] = st.number_input("Clusters", 2, 30, 3)
    if "Hierarchical" in names:
        kwargs["linkage"] = st.selectbox("Linkage", ["ward", "complete", "average", "single"])
    return kwargs


def configure():
    st.html('<div class="am-logo"><div class="am-symbol"><i></i><i></i><i></i></div>AutoML</div>')
    task = st.selectbox("Task", list(TARGETS), key="task")
    raw, filename, digest = source(task)
    with st.expander("Clean data", expanded=st.session_state.get("stage") == 1):
        cleaning = dict(
            drop=tuple(st.multiselect("Exclude columns", raw.columns, key=f"drop_{digest}_{task}")),
            missing=st.selectbox("Missing values", ["Impute", "Drop rows", "Drop columns"]),
            deduplicate=st.checkbox("Remove duplicate rows"),
        )
        st.caption("Imputation uses training rows only. Missing targets are never filled.")
    frame = clean(raw, **cleaning)
    target = None
    if task != "Clustering":
        target = st.selectbox(
            "Target", frame.columns, index=len(frame.columns) - 1, key=f"target_{task}_{digest}"
        )
    options = available(task)
    defaults = tuple(options[:3])
    names = tuple(st.multiselect("Models", options, default=defaults, key=f"models_{task}"))
    with st.expander("Training settings"):
        params = parameters(task, names)
        st.caption(f"Random seed {SEED}. All models use the same rows.")
        if task != "Clustering" and not BOOSTERS.keys() <= set(options):
            st.caption("Install requirements-boost.txt to enable XGBoost and CatBoost.")
    plan = Plan(task, names, target, **params)
    clicked = st.button(
        "Run comparison", type="primary", width="stretch", icon=":material/play_arrow:", key="train"
    )
    st.caption(f"{len(frame):,} rows · {len(frame.columns) - int(target is not None)} features")
    st.markdown("[Source code](https://github.com/cloris-lin/automl_webapp)")
    initial = (
        filename is None
        and not cleaning["drop"]
        and not cleaning["deduplicate"]
        and cleaning["missing"] == "Impute"
        and plan == Plan(task, defaults, TARGETS[task])
    )
    return raw, frame, filename, digest, cleaning, plan, clicked, initial


def heading(frame, filename, plan):
    name = filename or LABELS[plan.task]
    description = DESCRIPTIONS[plan.task] if not filename else "Compare models on your data."
    target = f" · Target: {escape(plan.target)}" if plan.target else ""
    group = (
        ("Parquet" if filename.lower().endswith(".parquet") else "CSV")
        if filename
        else "Synthetic sample"
    )
    st.html(
        f'<div class="am-kicker"><b></b>{plan.task} &nbsp;/&nbsp; {group}</div>'
        f'<div class="am-head" role="heading" aria-level="1">{escape(name)}</div>'
        f'<div class="am-descr">{description} &nbsp; {len(frame):,} rows{target}</div>'
    )


def summary(report, scores):
    task = report.task
    value = charts.number(scores.iloc[0, 0])
    cards = [
        ("Lowest error" if task == "Regression" else "Top model", scores.index[0]),
        (PRIMARY[task], value),
        (
            "Training / holdout" if report.n_test else "Rows clustered",
            f"{report.n_train:,} / {report.n_test:,}" if report.n_test else f"{report.n_train:,}",
        ),
    ]
    blocks = "".join(
        f'<div class="am-stat"><span>{label}</span><strong>{escape(text)}</strong></div>'
        for label, text in cards
    )
    st.html(f'<div class="am-summary">{blocks}</div>')


def manifest(report, plan, cleaning, digest, name):
    packages = {}
    for library in [
        "duckdb",
        "pyarrow",
        "numpy",
        "pandas",
        "scipy",
        "scikit-learn",
        "imbalanced-learn",
        "joblib",
        "streamlit",
        *BOOSTERS.values(),
    ]:
        try:
            packages[library] = version(library)
        except PackageNotFoundError:
            continue
    spec = dict(
        python=python_version(),
        packages=packages,
        source=digest,
        seed=SEED,
        features=report.features,
        model=name,
        cleaning=cleaning,
        plan=asdict(plan),
        train_rows=report.n_train,
        holdout_rows=report.n_test,
    )
    return json.dumps(spec, indent=2, ensure_ascii=False)


def results(report, plan, cleaning, digest):
    for model, message in report.errors.items():
        st.warning(f"{model} — {message}")
    scores = report.ranking()
    if scores.empty:
        return
    summary(report, scores)
    notes = {
        "Classification": "Ranked by macro F1. Precision and recall are also macro averages.",
        "Regression": "Lower MAE is better. MAE and RMSE use the target’s original units.",
        "Clustering": f"Silhouette uses {min(3000, report.n_train):,} fitted rows. Higher is better.",
    }
    with st.container(border=True):
        charts.title("Model comparison", notes[report.task])
        charts.leaderboard(scores, report.task)
    diagnostic, controls = st.columns([1.36, 1], gap="medium")
    with controls, st.container(border=True):
        charts.title("Inspect & export")
        name = st.selectbox("Selected model", scores.index, label_visibility="collapsed")
        item = report.results[name]
        slug = name.lower().replace(" ", "_")
        if name == "Hierarchical":
            st.caption("Fitted rows only. This estimator cannot predict clusters for new rows.")
        else:
            st.caption("Includes preprocessing and the fitted model. Supply the original features.")
        st.download_button(
            "Download model",
            export_model(item.fitted),
            f"{slug}.joblib",
            "application/octet-stream",
            icon=":material/download:",
            width="stretch",
            on_click="ignore",
        )
        if report.task == "Clustering":
            st.download_button(
                "Cluster assignments",
                item.detail.to_csv(index=False),
                f"{slug}_assignments.csv",
                "text/csv",
                on_click="ignore",
                width="stretch",
            )
        else:
            st.download_button(
                "Holdout results",
                item.detail.to_csv(),
                f"{slug}_holdout.csv",
                "text/csv",
                on_click="ignore",
                width="stretch",
            )
        with st.expander("Run details"):
            st.text(", ".join(report.features))
            st.download_button(
                "Settings & versions",
                manifest(report, plan, cleaning, digest, name),
                "run.json",
                "application/json",
                on_click="ignore",
            )
            st.download_button(
                "All scores", scores.to_csv(), "scores.csv", "text/csv", on_click="ignore"
            )
    with diagnostic, st.container(border=True):
        charts.diagnostic(report.task, item.detail)


def change_stage(stage):
    st.session_state.stage = stage


def pipeline_navigation(raw, frame, plan, report):
    ready = report is not None and bool(report.results)
    n_features = len(frame.columns) - int(plan.target is not None)
    stages = [
        ("Source", f"{len(raw):,} rows"),
        ("Prepare", f"{n_features} features"),
        ("Train", f"{len(report.results)} models" if ready else "Ready to fit"),
        ("Graph", "Ask the data" if ready else "Needs a fit"),
        ("Inspect", f"DuckDB · {report.n_test or report.n_train:,} rows" if ready else "DuckDB"),
        ("Export", "Model + Parquet" if ready else "Needs a fit"),
    ]
    current = st.session_state.get("stage", 3 if ready else 0)
    if current > 2 and not ready:
        current = 2
    with st.container(key="pipeline"):
        columns = st.columns(6, wrap=False)
        for i, (label, status) in enumerate(stages):
            columns[i].button(
                f"**{i + 1:02}  {label}**  \n{status}",
                key=f"stage_{i}",
                width="stretch",
                type="primary" if current == i else "secondary",
                disabled=i > 2 and not ready,
                on_click=change_stage,
                args=(i,),
            )
    return current


def source_view(raw, filename):
    charts.title(
        "Source data", "Use Dataset in the sidebar to switch between the sample, CSV and Parquet."
    )
    st.dataframe(raw, hide_index=True, height=300)
    if filename is None:
        a, b = st.columns(2)
        a.download_button(
            "Download sample CSV",
            raw.to_csv(index=False),
            "sample.csv",
            "text/csv",
            on_click="ignore",
        )
        b.download_button(
            "Download sample Parquet",
            parquet_bytes(raw),
            "sample.parquet",
            "application/vnd.apache.parquet",
            on_click="ignore",
        )
    charts.title("Column summary")
    st.dataframe(describe(raw), hide_index=True)
    numbers = raw.select_dtypes(include="number")
    if not numbers.empty:
        charts.title("Numeric statistics")
        st.dataframe(numbers.describe().T)


def preparation(raw, frame, plan):
    charts.title(
        "Preparation preview",
        f"{len(raw) - len(frame):,} rows removed · {len(raw.columns) - len(frame.columns)} columns removed · "
        f"{frame.isna().sum().sum():,} missing cells before fitting",
    )
    st.caption(
        "Use Clean data in the sidebar. Imputation, scaling, encoding and PCA are fitted after the split."
    )
    preview, plots = st.tabs(["Cleaned rows", "Explore"], key="preparation_tab", on_change="rerun")
    if preview.open:
        with preview:
            st.dataframe(frame, hide_index=True, height=300)
            steps = [
                "Median imputation and scaling for numeric inputs",
                "Mode imputation and one-hot encoding for categories",
            ]
            if plan.components:
                steps.append(f"PCA to {plan.components} components")
            if plan.sampler != "None":
                steps.append(plan.sampler + " on training rows")
            charts.title("At fit time")
            for step in steps:
                st.write("• " + step)
    if plots.open:
        with plots:
            charts.explore(frame)


def export_view(report, features, plan, cleaning, digest):
    charts.title(
        "Export a run",
        "The pipeline retains its fitted decision rule. Inspection sliders only change the preview.",
    )
    ranking = report.ranking().index
    last = st.session_state.get("scenario")
    name = st.selectbox(
        "Fitted model",
        ranking,
        index=int(ranking.get_loc(last.name)) if last else 0,
        key="export_model",
    )
    item = report.results[name]
    slug = name.lower().replace(" ", "_")
    rows = output_rows(features, item)
    if name == "Hierarchical":
        st.info("Hierarchical clustering provides fitted assignments only.")
    a, b, c = st.columns(3)
    a.download_button(
        "Fitted pipeline",
        export_model(item.fitted),
        f"{slug}.joblib",
        "application/octet-stream",
        width="stretch",
        on_click="ignore",
    )
    b.download_button(
        "Scored rows",
        parquet_bytes(rows),
        f"{slug}.parquet",
        "application/vnd.apache.parquet",
        width="stretch",
        on_click="ignore",
    )
    c.download_button(
        "Run settings",
        manifest(report, plan, cleaning, digest, name),
        "run.json",
        "application/json",
        width="stretch",
        on_click="ignore",
    )
    st.caption(
        "Scored rows include raw input features. Treat this file as private if the source is sensitive."
    )
    st.dataframe(rows, hide_index=True, height=340)
    with st.expander("Input columns and package versions"):
        st.json(json.loads(manifest(report, plan, cleaning, digest, name)))


def render():
    st.set_page_config(
        page_title="AutoML · Prediction graph", page_icon=":material/analytics:", layout="wide"
    )
    st.html(Path(__file__).with_name("style.css"))
    with st.sidebar:
        try:
            raw, frame, filename, digest, cleaning, plan, clicked, initial = configure()
        except ValueError as exc:
            st.session_state.pop("active", None)
            st.error(str(exc))
            return
    heading(frame, filename, plan)
    signature = (digest, cleaning, plan)
    if st.session_state.get("active") != signature:
        st.session_state.pop("report", None)
        st.session_state.active = signature
        _reset_graph()
        if "stage" not in st.session_state and filename is not None:
            change_stage(0)
        st.session_state.pop("failure", None)
    if clicked or (
        initial and "report" not in st.session_state and "failure" not in st.session_state
    ):
        st.session_state.pop("report", None)
        st.session_state.pop("failure", None)
        try:
            with st.spinner("Fitting models…"):
                st.session_state.report = run(frame, plan)
        except ValueError as exc:
            st.session_state.failure = str(exc)
    if clicked:
        _reset_graph()
        change_stage(3 if st.session_state.get("report") and st.session_state.report.results else 2)
    report = st.session_state.get("report")
    current = pipeline_navigation(raw, frame, plan, report)
    if current == 0:
        source_view(raw, filename)
    elif current == 1:
        preparation(raw, frame, plan)
    elif current == 2:
        if "failure" in st.session_state:
            st.error(st.session_state.failure)
        elif report is not None:
            results(report, plan, cleaning, digest)
        else:
            st.info("Choose Run comparison in the sidebar to fit these settings.")
            st.dataframe(frame.head(10), hide_index=True)
    elif current == 3:
        graph_view(frame[list(report.features)], report)
    elif current == 4:
        inspect_models(frame[list(report.features)], report)
    else:
        export_view(report, frame[list(report.features)], plan, cleaning, digest)
