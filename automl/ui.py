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
from .data import TARGETS, clean, describe, example, read_csv
from .experiment import PRIMARY, export_model, run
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
    choice = st.selectbox("Dataset", ["Machining sample", "Upload CSV"], key="source")
    if choice == "Machining sample":
        return example(task), None, "sample"
    upload = st.file_uploader("UTF-8 CSV", type=["csv"], key="csv")
    if upload is None:
        st.session_state.pop("active", None)
        st.info("Select a CSV file with headers to begin.")
        st.stop()
    raw = upload.getvalue()
    return read_csv(raw), upload.name, sha256(raw).hexdigest()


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
    with st.expander("Clean data"):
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
    return frame, filename, digest, cleaning, plan, clicked, initial


def heading(frame, filename, plan):
    name = filename or LABELS[plan.task]
    description = DESCRIPTIONS[plan.task] if not filename else "Compare models on your CSV."
    target = f" · Target: {escape(plan.target)}" if plan.target else ""
    group = "Uploaded CSV" if filename else "Synthetic sample"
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


def render():
    st.set_page_config(
        page_title="AutoML · Model comparison", page_icon=":material/analytics:", layout="wide"
    )
    st.html(Path(__file__).with_name("style.css"))
    with st.sidebar:
        try:
            frame, filename, digest, cleaning, plan, clicked, initial = configure()
        except ValueError as exc:
            st.session_state.pop("active", None)
            st.error(str(exc))
            return
    heading(frame, filename, plan)
    signature = (digest, cleaning, plan)
    if st.session_state.get("active") != signature:
        st.session_state.pop("report", None)
        st.session_state.active = signature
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
    compare, data, graphs = st.tabs(["Results", "Data summary", "Explore"])
    with compare:
        if "failure" in st.session_state:
            st.error(st.session_state.failure)
        elif "report" in st.session_state:
            results(st.session_state.report, plan, cleaning, digest)
        else:
            st.info("Choose Run comparison in the sidebar to fit these settings.")
            st.dataframe(frame.head(10), hide_index=True)
    with data:
        charts.title(
            "Cleaned data",
            f"{frame.duplicated().sum():,} duplicate rows · "
            f"{frame.isna().sum().sum():,} missing cells before imputation",
        )
        st.dataframe(frame, hide_index=True, height=300)
        if filename is None:
            st.download_button(
                "Download sample CSV",
                frame.to_csv(index=False),
                "sample.csv",
                "text/csv",
                on_click="ignore",
            )
        charts.title("Column summary")
        st.dataframe(describe(frame), hide_index=True)
        numbers = frame.select_dtypes(include="number")
        if not numbers.empty:
            charts.title("Numeric statistics")
            st.dataframe(numbers.describe().T)
    with graphs:
        charts.explore(frame)
