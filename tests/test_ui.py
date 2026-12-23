"""Run the actual app and its widget callbacks, without a separate server."""

from pathlib import Path

import pytest
from streamlit.testing.v1 import AppTest

MAIN = Path(__file__).resolve().parents[1] / "main.py"


@pytest.fixture
def app():
    return AppTest.from_file(str(MAIN), default_timeout=25).run()


def downloads(app):
    assert not app.exception
    return [btn.label for btn in app.download_button]


def test_results_survive_exploration_and_change_with_settings(app):
    assert "Download model" in downloads(app)
    assert app.session_state["report"].n_test == 120
    axis = next(box for box in app.selectbox if box.label == "X axis")
    axis.select("tool_wear_mm").run()
    assert "Download model" in downloads(app)
    app.slider[0].set_value(30).run()
    assert "Download model" not in downloads(app)
    app.button(key="train").click().run()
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
    app.selectbox(key="source").select("Upload CSV").run()
    assert "Download model" not in downloads(app)
    content = "value,label\n" + "".join(f"{i},{i % 2}\n" for i in range(90))
    app.file_uploader[0].upload("demo.csv", content.encode(), "text/csv").run()
    app.button(key="train").click().run()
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
    app.selectbox(key="source").select("Upload CSV").run()
    content = "x,y\n" + "".join(f"{n},{n * n}\n" for n in range(75))
    app.file_uploader[0].upload("high.csv", content.encode(), "text/csv").run()
    assert not app.exception
    app.button(key="train").click().run()
    assert len(app.error)
    assert "Download model" not in downloads(app)


def test_dropping_features_refreshes_results(app):
    drop = next(box for box in app.multiselect if box.label == "Exclude columns")
    drop.select("coolant_deg_c").run()
    assert "Download model" not in downloads(app)
    app.button(key="train").click().run()
    assert "Download model" in downloads(app)
    assert len(app.session_state["report"].features) == 5
