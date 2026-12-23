"""Run the actual app and its widget callbacks, without a separate server."""

from pathlib import Path

import pytest
from streamlit.testing.v1 import AppTest

MAIN = Path(__file__).resolve().parents[1] / "main.py"


@pytest.fixture
def app():
    return (
        AppTest.from_file(str(MAIN), default_timeout=25).run().button(key="stage_2").click().run()
    )


def downloads(app):
    assert not app.exception
    return [btn.label for btn in app.download_button]


def test_results_survive_exploration_and_change_with_settings(app):
    assert "Download model" in downloads(app)
    assert app.session_state["report"].n_test == 120
    report = app.session_state["report"]
    app.button(key="stage_1").click().run()
    app.session_state["preparation_tab"] = "Explore"
    app.run()
    axis = next(box for box in app.selectbox if box.label == "X axis")
    axis.select("tool_wear_mm").run()
    assert app.session_state["report"] is report
    app.button(key="stage_2").click().run()
    assert "Download model" in downloads(app)
    app.slider[0].set_value(30).run()
    assert "Download model" not in downloads(app)
    app.button(key="train").click().run().button(key="stage_2").click().run()
    assert app.session_state["report"].n_test == 180
    assert "Download model" in downloads(app)


def test_switch_tasks_and_cluster_exports(app):
    app.selectbox(key="task").select("Regression").run()
    assert "Download model" in downloads(app)
    assert "inspection" not in app.session_state["report"].features
    app.selectbox(key="task").select("Clustering").run()
    assert "Cluster assignments" in downloads(app)
    assert "Holdout results" not in downloads(app)
    assert app.session_state["report"].n_test == 0
    next(box for box in app.selectbox if box.label == "Selected model").select("Hierarchical").run()
    assert any("cannot predict" in c.value for c in app.caption)


def test_upload_replace_same_filename_and_handle_bad_input(app):
    app.selectbox(key="source").select("Upload CSV or Parquet").run()
    assert "Download model" not in downloads(app)
    content = "value,label\n" + "".join(f"{i},{i % 2}\n" for i in range(90))
    app.file_uploader[0].upload("demo.csv", content.encode(), "text/csv").run()
    app.button(key="train").click().run().button(key="stage_2").click().run()
    assert "Download model" in downloads(app)
    assert app.session_state["report"].n_test == 18
    app.file_uploader[0].set_value(
        [("demo.csv", content.replace("0,0", "5,0").encode(), "text/csv")]
    ).run()
    assert "Download model" not in downloads(app)
    app.file_uploader[0].set_value([("demo.csv", b"\xff\xfe", "text/csv")]).run()
    assert "Download model" not in downloads(app)
    assert any("UTF-8" in e.value for e in app.error)


def test_numeric_only_no_low_cardinality_columns(app):
    app.selectbox(key="source").select("Upload CSV or Parquet").run()
    content = "x,y\n" + "".join(f"{n},{n * n}\n" for n in range(75))
    app.file_uploader[0].upload("high.csv", content.encode(), "text/csv").run()
    assert not app.exception
    app.button(key="train").click().run().button(key="stage_2").click().run()
    assert len(app.error)
    assert "Download model" not in downloads(app)


def test_dropping_features_refreshes_results(app):
    drop = next(box for box in app.multiselect if box.label == "Exclude columns")
    drop.select("coolant_deg_c").run()
    assert "Download model" not in downloads(app)
    app.button(key="train").click().run().button(key="stage_2").click().run()
    assert "Download model" in downloads(app)
    assert len(app.session_state["report"].features) == 5


def test_graph_questions_and_threshold_carry_over_between_stages():
    app = AppTest.from_file(str(MAIN), default_timeout=25).run()
    assert not app.exception
    report = app.session_state["report"]
    app.button(key="q_group").click().run()
    assert app.session_state["graph_focus"].startswith("group:")
    app.chat_input[0].set_value("門檻降到30%呢？").run()
    assert not app.exception
    assert app.slider(key="map_threshold").value == 30
    assert "漏判" in app.session_state["graph_history"][-1][1]
    assert any("At 50%" in fact for fact in app.session_state["graph_history"][-1][3])
    app.button(key="stage_4").click().run()
    assert not app.exception and app.slider(key="map_threshold").value == 30
    app.slider(key="map_threshold").set_value(40).run()
    app.selectbox(key="map_model").select("KNN").run()
    app.button(key="stage_3").click().run()
    assert app.slider(key="map_threshold").value == 40
    assert app.session_state["scenario"].name == "KNN"
    app.button(key="stage_5").click().run()
    assert app.selectbox(key="export_model").value == "KNN"
    assert "Scored rows" in downloads(app)
    assert app.session_state["report"] is report
    app.button(key="stage_3").click().run()
    app.button(key="reset_map").click().run()
    assert not app.exception
    assert not app.session_state["graph_history"]
    assert app.slider(key="map_threshold").value == 50


@pytest.mark.parametrize("task", ["Regression", "Clustering"])
def test_graph_then_inspect_without_binary_probabilities(app, task):
    app.selectbox(key="task").select(task).run()
    app.button(key="stage_3").click().run()
    assert not app.exception
    app.button(key="q_group").click().run()
    assert app.session_state["graph_history"]
    app.button(key="stage_4").click().run()
    assert not app.exception
    assert any(label.startswith("Parquet") for label in downloads(app))
    app.selectbox(key="task").select("Classification").run()
    assert not app.exception
    assert "graph_history" not in app.session_state
