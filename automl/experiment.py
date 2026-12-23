"""One split per comparison. The holdout never participates in fitting."""

from dataclasses import dataclass, field
from io import BytesIO

import joblib
import numpy as np
import pandas as pd
from imblearn.pipeline import Pipeline
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    mean_absolute_error,
    precision_recall_fscore_support,
    r2_score,
    root_mean_squared_error,
    silhouette_score,
)
from sklearn.model_selection import train_test_split
from sklearn.utils.multiclass import type_of_target

from .data import TARGETS
from .models import SAMPLERS, SEED, Plan, available, pipeline

PRIMARY = {"Classification": "Macro F1", "Regression": "MAE", "Clustering": "Silhouette"}


@dataclass
class Result:
    fitted: Pipeline
    scores: dict[str, float]
    detail: pd.DataFrame
    outcomes: pd.DataFrame
    probabilities: pd.DataFrame | None = None


@dataclass
class Run:
    task: str
    n_train: int
    n_test: int
    features: tuple[str, ...]
    results: dict[str, Result] = field(default_factory=dict)
    errors: dict[str, str] = field(default_factory=dict)

    def ranking(self):
        values = {name: result.scores for name, result in self.results.items()}
        frame = pd.DataFrame.from_dict(values, orient="index").rename_axis("Model")
        if frame.empty:
            return frame
        return frame.sort_values(
            PRIMARY[self.task], ascending=self.task == "Regression", kind="stable"
        )


def export_model(fitted):
    buffer = BytesIO()
    joblib.dump(fitted, buffer, compress=3)
    return buffer.getvalue()


def split(frame: pd.DataFrame, plan: Plan):
    if plan.task not in TARGETS or not plan.models:
        raise ValueError("Choose a task and at least one model.")
    if len(set(plan.models)) != len(plan.models) or set(plan.models) - set(available(plan.task)):
        raise ValueError("Choose distinct, installed models for this task.")
    if plan.sampler not in SAMPLERS or (plan.task != "Classification" and plan.sampler != "None"):
        raise ValueError("Balancing is only available for classification.")
    if len(frame) < 3 or frame.shape[1] < 1:
        raise ValueError("Include at least three rows and one feature.")
    if plan.task == "Clustering":
        if plan.target is not None:
            raise ValueError("Clustering does not use a target.")
        if not 2 <= plan.clusters < len(frame):
            raise ValueError("Choose at least two clusters and fewer clusters than rows.")
        return frame, None, None, None
    if plan.target not in frame or len(frame.columns) < 2:
        raise ValueError("Choose one target and keep at least one other column as a feature.")
    x, y = frame.drop(columns=plan.target), frame[plan.target]
    if y.isna().any():
        raise ValueError("The target has missing values. Drop those rows or choose another target.")
    if not 0 < plan.test_percent < 100:
        raise ValueError("The holdout percentage must be between 0 and 100.")
    n_test = int(np.ceil(len(frame) * plan.test_percent / 100))
    if min(n_test, len(frame) - n_test) < 2:
        raise ValueError("Keep at least two rows in both training and holdout sets.")
    stratify = None
    if plan.task == "Classification":
        counts = y.value_counts()
        if type_of_target(y) not in {"binary", "multiclass"} or not 2 <= len(counts) <= 100:
            raise ValueError(
                "Choose a target with 2–100 discrete classes, or switch to regression."
            )
        if counts.min() < 2 or min(n_test, len(frame) - n_test) < len(counts):
            raise ValueError(
                "Each class needs two rows and room in both sets. Change the split or data."
            )
        stratify = y
    else:
        if not pd.api.types.is_numeric_dtype(y) or not np.isfinite(y).all() or y.nunique() < 2:
            raise ValueError("Choose a numeric regression target with at least two finite values.")
        y = y.astype(float)
    parts = train_test_split(x, y, test_size=n_test, stratify=stratify, random_state=SEED)
    if stratify is not None and any(part.nunique() != y.nunique() for part in parts[2:]):
        raise ValueError("A rare class is missing from one set. Adjust the split or add examples.")
    return parts


def evaluate(fitted, test_x, test_y, task):
    predicted = np.asarray(fitted.predict(test_x)).reshape(-1)
    if task == "Classification":
        labels = np.unique(test_y)
        precision, recall, f1, _ = precision_recall_fscore_support(
            test_y, predicted, labels=labels, average="macro", zero_division=0
        )
        scores = {
            "Macro F1": f1,
            "Accuracy": accuracy_score(test_y, predicted),
            "Precision": precision,
            "Recall": recall,
        }
        matrix = confusion_matrix(test_y, predicted, labels=labels)
        detail = pd.DataFrame(matrix, index=labels, columns=labels)
    else:
        scores = {
            "MAE": mean_absolute_error(test_y, predicted),
            "RMSE": root_mean_squared_error(test_y, predicted),
            "R²": r2_score(test_y, predicted) if test_y.nunique() > 1 else np.nan,
        }
        detail = pd.DataFrame({"Observed": test_y, "Predicted": predicted})
    outcomes = pd.DataFrame({"Actual": test_y, "Prediction": predicted}, index=test_x.index)
    proba = None
    if task == "Classification" and len(labels) == 2 and hasattr(fitted, "predict_proba"):
        proba = pd.DataFrame(
            fitted.predict_proba(test_x), index=test_x.index, columns=fitted.classes_
        )
    return Result(fitted, scores, detail, outcomes, proba)


def cluster(fitted, frame):
    labels = fitted.named_steps["model"].labels_
    if not 2 <= len(np.unique(labels)) < len(frame):
        raise ValueError("The fit collapsed to one cluster. Check for identical samples.")
    # Use the very same feature space (including PCA) used by the estimator.
    coordinates = fitted[:-1].transform(frame)
    if len(frame) > 3000:
        indices = np.random.default_rng(SEED).choice(len(frame), size=3000, replace=False)
        coordinates, sampled = coordinates[indices], labels[indices]
    else:
        sampled = labels
    score = silhouette_score(coordinates, sampled)
    detail = pd.DataFrame({"Clean row": np.arange(1, len(frame) + 1), "Cluster": labels})
    return Result(fitted, {"Silhouette": score}, detail, detail[["Cluster"]])


def run(frame: pd.DataFrame, plan: Plan) -> Run:
    frame = frame.reset_index(drop=True)
    train_x, test_x, train_y, test_y = split(frame, plan)
    if train_x.isna().all().any():
        raise ValueError("A feature is empty in the training data. Remove it or change the split.")
    if not (train_x.nunique() > 1).any():
        raise ValueError("Keep at least one feature that varies between rows.")
    report = Run(plan.task, len(train_x), 0 if test_x is None else len(test_x), tuple(train_x))
    for name in plan.models:
        try:
            if name == "Hierarchical" and len(train_x) > 5000:
                raise ValueError("Use at most 5,000 rows for hierarchical clustering.")
            fitted = pipeline(name, plan, train_x, train_y)
            fitted.fit(train_x, train_y)
            if plan.task == "Classification" and len(fitted.classes_) != train_y.nunique():
                raise ValueError("Sampling removed a class. Change the balancing method.")
            report.results[name] = (
                cluster(fitted, train_x)
                if plan.task == "Clustering"
                else evaluate(fitted, test_x, test_y, plan.task)
            )
        except (ValueError, TypeError, RuntimeError, ImportError, OSError, ArithmeticError) as exc:
            report.errors[name] = str(exc)
    return report
