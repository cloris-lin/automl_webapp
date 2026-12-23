"""Compare graph evidence and DuckDB counts against the original prediction rows."""

import json
from unittest.mock import patch

import pandas as pd
import pytest

from automl.analysis import analyze, parquet_bytes, segments
from automl.data import TARGETS, example, read_parquet
from automl.experiment import run
from automl.graph import case_key, make_graph, option, threshold_from
from automl.models import Plan
from automl.retrieval import ask, local_explanation

MODEL = "Random forest"
TASK = "Classification"


@pytest.fixture(scope="module")
def sample():
    frame = example(TASK)
    report = run(frame, Plan(TASK, (MODEL, "KNN", "Logistic regression"), "inspection"))
    return frame[list(report.features)], report


def graph_at(sample, cut=0.5, row=None):
    return make_graph(*sample, MODEL, "material", cut, "Review", "Missed", row)


def test_duckdb_thresholds_use_frozen_scores_and_clean_row_keys(sample):
    features, report = sample
    item = report.results[MODEL]
    original = item.outcomes.copy()
    probabilities = item.probabilities.copy()
    p = probabilities.Review
    positive = original.Actual.eq("Review")
    for level in (0, 30, 50, 100):
        result = analyze(features, item, TASK, "material", level / 100, "Review")
        assert result.total.n == 120
        assert result.groups.n.sum() == 120
        assert result.groups.eligible.sum() == result.total.eligible == positive.sum()
        missed = (positive & (p < level / 100)).sum()
        extra = (~positive & (p >= level / 100)).sum()
        assert result.curve.iloc[level].missed == result.groups.flagged.sum() == missed
        assert result.curve.iloc[level].extra == result.total.extra == extra
        assert result.rows["Clean row"].tolist() == list(original.index + 1)
        assert (
            result.rows["input.material"].tolist()
            == features.loc[original.index, "material"].tolist()
        )
    pd.testing.assert_frame_equal(item.outcomes, original)
    pd.testing.assert_frame_equal(item.probabilities, probabilities)


def test_no_string_interpolation_into_sql(sample):
    features, report = sample
    unusual = "SELECT 'measure'; --"
    frame = features.rename(columns={"material": unusual})
    result = analyze(frame, report.results[MODEL], TASK, unusual, 0.5, "Review")
    assert unusual not in result.sql
    assert result.total.n == report.n_test
    labels = segments(pd.Series(["Missing", "Missing *", None, "Other values", "鋁"]))
    assert labels.nunique() == 5


def test_multiclass_without_probability_uses_original_labels():
    data = example(TASK).drop(columns="inspection")
    report = run(data, Plan(TASK, ("KNN",), "material"))
    item = report.results["KNN"]
    audit = analyze(data[list(report.features)], item, TASK, "coolant_deg_c", 0.5, "Brass")
    assert audit.curve is None
    assert audit.total.eligible == (item.outcomes.Actual == "Brass").sum()
    assert (
        audit.rows.Outcome.eq("Correct").tolist()
        == (item.outcomes.Actual == item.outcomes.Prediction).tolist()
    )
    assert not audit.rows.Segment.isna().any()


@pytest.mark.parametrize(
    ("task", "name", "cut", "label"),
    [
        ("Regression", "Linear regression", 0.25, "Outside"),
        ("Clustering", "K-Means", 1, "Selected"),
    ],
)
def test_graph_and_counts_for_other_tasks(task, name, cut, label):
    data = example(task)
    report = run(data, Plan(task, (name,), TARGETS[task]))
    graph, audit, outcome = make_graph(
        data[list(report.features)], report, name, "material", cut, None, label
    )
    assert outcome == label and audit.curve is None
    assert ("holdout" in graph.nodes) == bool(report.n_test)
    expected = audit.rows["Absolute error"] > cut if report.n_test else audit.rows.Cluster == cut
    assert audit.total.flagged == expected.sum()
    assert audit.rows.Outcome.eq(label).tolist() == expected.tolist()
    assert all(k in graph.nodes for edge in graph.edges for k in edge)


def test_group_rate_and_row_path_share_same_evidence(sample):
    graph, audit, _ = graph_at(sample)
    ref, text = ask("哪種材料漏判率最高？", graph, audit, "out:Missed", TASK, 0.5, MODEL)
    top = audit.groups.iloc[0]
    assert ref == "group:" + top.segment
    assert f"{top.flagged}/{top.eligible}" in text
    row_key, row_text = ask("Show an example row", graph, audit, ref, TASK, 0.5, MODEL)
    assert row_key.startswith("row:") and top.segment in row_text
    path = graph.context(row_key)
    keys = {n.key for n in path}
    assert keys == {ref, row_key, "source", "fit", "holdout", "model:" + MODEL, "out:Missed"}
    opt = option(graph, row_key, path)
    for layout in [opt, *[entry["option"] for entry in opt["media"]]]:
        assert [v["id"] for v in layout["series"][0]["data"]] == list(graph.nodes)
    assert graph.retrieve("training split") == "fit"
    assert graph.retrieve("測試集") == "holdout"
    assert graph.retrieve("未知的天氣預報") is None
    assert graph.retrieve("What is the weather in Paris?") is None
    assert ask("What is the F1?", graph, audit, ref, TASK, 0.5, MODEL)[0] == "model:" + MODEL
    assert ask("哪個模型最好？", graph, audit, ref, TASK, 0.5, MODEL)[0] == graph.top_model


def test_request_an_unshown_row_and_follow_threshold(sample):
    _, audit, _ = graph_at(sample)
    rid = int(audit.rows.loc[audit.rows.Outcome == "Correct", "Clean row"].iloc[-1])
    graph, audit, outcome = graph_at(sample, 0.3, rid)
    row = audit.rows[audit.rows["Clean row"] == rid].iloc[0]
    assert outcome == row.Outcome
    key, text = ask(f"第 {rid} 筆", graph, audit, "source", TASK, 0.3, MODEL)
    assert key == f"row:{rid}" and f"{row.Probability:.1%}" in text
    _, comparison = ask("門檻降到30%呢？", graph, audit, "source", TASK, 0.3, MODEL)
    assert f"漏判 {audit.curve.iloc[50].missed} → {audit.total.flagged}" in comparison
    assert f"誤報 {audit.curve.iloc[50].extra} → {audit.total.extra}" in comparison
    assert "outside" in ask("row #700", graph, audit, key, TASK, 0.3, MODEL)[1]
    assert "0%" in ask("threshold 120%", graph, audit, key, TASK, 0.3, MODEL)[1]
    assert case_key("門檻 30%") is None and threshold_from("第 30 筆") is None
    assert threshold_from("-20%") is None and threshold_from("30％") == 30


def test_optional_ollama_only_receives_bounded_local_evidence(sample, monkeypatch):
    graph, _, _ = graph_at(sample)
    with patch("automl.retrieval.http.client.HTTPConnection") as connection:
        monkeypatch.delenv("AUTOML_OLLAMA_MODEL", raising=False)
        assert local_explanation("question", "answer", []) is None
        monkeypatch.setenv("AUTOML_OLLAMA_MODEL", "cloud-test")
        assert local_explanation("question", "answer", []) is None
        connection.assert_not_called()
        monkeypatch.setenv("AUTOML_OLLAMA_MODEL", "demo")
        response = connection.return_value.getresponse.return_value
        response.status = 200
        response.read.return_value = b'{"message":{"content":"summary"}}'
        assert local_explanation("question", "answer", list(graph.nodes.values())) == "summary"
        connection.assert_called_once_with("127.0.0.1", 11434, timeout=16)
        method, url, body, _ = connection.return_value.request.call_args.args
        assert (method, url) == ("POST", "/api/chat")
        prompt = json.loads(json.loads(body)["messages"][1]["content"])
        assert len(prompt["evidence"]) == 8
        assert set(prompt["evidence"][0]) == {"id", "fact"}
        connection.return_value.request.side_effect = TimeoutError()
        assert local_explanation("question", "answer", []) is None


def test_parquet_round_trip_and_validation():
    frame = example(TASK)
    pd.testing.assert_frame_equal(frame, read_parquet(parquet_bytes(frame)))
    with pytest.raises(ValueError):
        read_parquet(b"bad file")
    with pytest.raises(ValueError, match="flat"):
        read_parquet(parquet_bytes(pd.DataFrame({"values": [[1, 2]]})))
    with pytest.raises(ValueError, match="infinite"):
        read_parquet(parquet_bytes(pd.DataFrame({"x": [float("inf")]})))
