from io import BytesIO

import joblib
import numpy as np
import pandas as pd
import pytest
from sklearn.metrics import silhouette_score

from automl.data import TARGETS, example
from automl.experiment import export_model, run, split
from automl.models import Plan, available


@pytest.mark.parametrize("task,model", [(t, m) for t in TARGETS for m in available(t)])
def test_every_installed_model_can_be_exported_and_reloaded(task, model):
    data = example(task)
    plan = Plan(task, (model,), TARGETS[task], forest_trees=25, xgb_trees=15, cat_trees=15)
    report = run(data, plan)
    assert not report.errors
    result = report.results[model]
    deployed = joblib.load(BytesIO(export_model(result.fitted)))
    assert list(deployed.feature_names_in_) == list(report.features)
    assert np.isfinite(list(result.scores.values())).all()
    if model == "Hierarchical":
        assert not hasattr(deployed, "predict")
        assert len(result.detail) == len(data)
        np.testing.assert_array_equal(deployed[-1].labels_, result.detail.Cluster)
    else:
        new = data[list(report.features)].head(4).copy()
        new.loc[0, "material"] = "Titanium"
        new.loc[1, "coolant_deg_c"] = np.nan
        pred = deployed.predict(new)
        np.testing.assert_array_equal(pred, result.fitted.predict(new))
        if task == "Classification":
            assert set(pred) <= {"Review", "Pass"}
            assert result.detail.values.sum() == report.n_test


def test_nonlast_target_regression_uses_real_units_and_feature_scale():
    x = np.linspace(1.0, 6.0, 80) ** 2
    data = pd.DataFrame({"price": 302.5 + x * 7.9, "x": x})
    plan = Plan("Regression", ("Linear regression",), "price")
    report = run(data, plan)
    result = report.results["Linear regression"]
    assert report.features == ("x",)
    assert result.scores["MAE"] < 1e-10
    assert result.fitted.predict(pd.DataFrame({"x": [55.0]}))[0] == pytest.approx(737.0)


@pytest.mark.parametrize("sampler", ["Oversample", "Undersample", "SMOTEENN"])
def test_train_only_imputation_scaling_pca_and_sampling(sampler):
    data = example("Classification").drop(columns="material")
    data = data[["inspection", *data.columns[:-1]]]
    plan = Plan(
        "Classification", ("Logistic regression",), "inspection", sampler=sampler, components=2
    )
    train, test, train_y, test_y = split(data, plan)
    data.loc[test.index, "feed_mm_min"] = 987654
    report = run(data, plan)
    assert not report.errors
    result = report.results["Logistic regression"]
    numeric = result.fitted.named_steps["features"].named_transformers_["numeric"]
    np.testing.assert_allclose(numeric.named_steps["impute"].statistics_, train.median())
    assert numeric.named_steps["scale"].n_samples_seen_ == len(train_y)
    assert result.fitted.named_steps["pca"].n_samples_ == len(train_y)
    assert result.detail.sum(axis=1).to_dict() == test_y.value_counts().to_dict()
    assert "balance" in result.fitted.named_steps
    assert len(joblib.load(BytesIO(export_model(result.fitted))).predict(test)) == len(test)


def test_unknown_category_is_never_seen_by_the_encoder_during_training():
    data = example("Classification")
    plan = Plan("Classification", ("KNN",), "inspection")
    test = split(data, plan)[1]
    data.loc[test.index, "material"] = "HoldoutOnly"
    result = run(data, plan).results["KNN"]
    encoder = result.fitted[0].named_transformers_["categorical"].named_steps["encode"]
    assert "HoldoutOnly" not in encoder.categories_[0]


def test_selection_order_cannot_swap_models_or_predictions():
    data = example("Regression")
    first = run(data, Plan("Regression", ("KNN", "Linear regression"), "roughness_um"))
    second = run(data, Plan("Regression", ("Linear regression", "KNN"), "roughness_um"))
    pd.testing.assert_frame_equal(first.ranking(), second.ranking())
    assert first.results["KNN"].fitted[-1].n_neighbors == 5
    assert first.results["KNN"].detail.index.equals(
        second.results["Linear regression"].detail.index
    )
    assert first.ranking().MAE.is_monotonic_increasing


def test_invalid_model_does_not_hide_successful_result():
    data = example("Classification")
    report = run(
        data, Plan("Classification", ("KNN", "Random forest"), "inspection", neighbors=999)
    )
    assert list(report.errors) == ["KNN"]
    assert list(report.results) == ["Random forest"]


def test_clustering_uses_fitted_geometry():
    data = example("Clustering")
    report = run(data, Plan("Clustering", ("Hierarchical", "K-Means"), components=2))
    for item in report.results.values():
        x = item.fitted[:-1].transform(data)
        assert item.scores["Silhouette"] == pytest.approx(silhouette_score(x, item.detail.Cluster))


def test_classification_multiclass_and_distinct_labels():
    data = example("Clustering")
    report = run(data, Plan("Classification", ("KNN",), "material"))
    assert report.results["KNN"].detail.shape == (3, 3)


@pytest.mark.parametrize(
    "plan,pattern",
    [
        (Plan("Regression", (), "a"), "at least one"),
        (Plan("Classification", ("KNN",), "b"), "Each class"),
        (Plan("Regression", ("KNN",), "c"), "missing"),
        (Plan("Regression", ("KNN",), "d"), "numeric"),
        (Plan("Regression", ("KNN",), "a", sampler="Oversample"), "Balancing"),
        (Plan("Clustering", ("K-Means",), clusters=10), "clusters"),
        (Plan("Clustering", ("K-Means",), target="c"), "target"),
        (Plan("Regression", ("KNN",), "a", test_percent=5), "two rows"),
    ],
)
def test_checks_before_fit(plan, pattern):
    data = pd.DataFrame(
        {"a": range(10), "b": [0] * 9 + [1], "c": [np.nan] + list(range(9)), "d": ["str"] * 10}
    )
    with pytest.raises(ValueError, match=pattern):
        run(data, plan)


def test_empty_features_and_excess_pca_are_actionable_errors():
    df = example("Regression")
    with pytest.raises(ValueError, match="empty"):
        run(df.assign(empty=np.nan), Plan("Regression", ("KNN",), "roughness_um"))
    report = run(df, Plan("Regression", ("KNN",), "roughness_um", components=500))
    assert "PCA" in report.errors["KNN"]
