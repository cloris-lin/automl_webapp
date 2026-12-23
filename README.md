# AutoML · Prediction graph

I rebuilt [Youssef Chafiqui’s original Streamlit AutoML app](https://github.com/cloris-lin/automl_webapp/blob/a328560151d8cc4d111b3d802262be1bc3fbfa03/main.py) and added an interactive prediction graph.

**Which cases did the model miss, and what would it cost to catch them?**

Train tabular models, trace a prediction back to its inputs and test a different decision threshold on the same rows. Streamlit renders the interactive graph and chat. DuckDB computes group rates, threshold curves and evidence paths in memory. The included demo runs without an API key.

![A question about row 582 highlights its path through the random forest, missed cases and aluminum group](screenshots/graph.png)

## Run locally

Use Python 3.11–3.13. On Windows, double-click **start.bat**. On any supported platform, run the following command from the project directory.

```bash
python start.py
```

The launcher creates a project-local virtual environment, installs dependencies and opens Streamlit on [localhost](http://127.0.0.1:8501). The first run and dependency changes require internet access. The example data and graph run locally.

If you manage your own environment, run these commands instead.

```bash
python -m pip install -r requirements.txt
python -m streamlit run main.py
```

For XGBoost and CatBoost, install `requirements-boost.txt` in the environment that runs Streamlit and restart the app. With the launcher, use `.venv\Scripts\python.exe -m pip install -r requirements-boost.txt` on Windows or `.venv/bin/python -m pip install -r requirements-boost.txt` on macOS and Linux.

## Try one investigation

The app opens on **Graph** with a synthetic inspection dataset and a fixed split (seed 42). A random forest scored 120 held-out parts. Of those, 31 needed a second inspection.

1. Ask **Which group has the highest rate?** At the initial 50% threshold, the model missed 3 of 10 aluminum parts that needed review. The denominator is the 10 positives among 42 aluminum parts.
2. Click **Aluminum** and then **#582**, or type **第 582 筆呢？** The part needed review. The model assigned 40.8% to that class and let it pass.
3. Ask **那這筆調到 30% 呢？** The same part now goes to review. Ask **門檻降到 30% 呢？** to compare the full holdout against 50%.
4. Open **Inspect**. The model, grouping feature and threshold carry over. Select a bar to filter rows, inspect the SQL or download the matching records as Parquet.

| Review threshold | Missed out of 31 | False alarms out of 89 | Total sent to review |
| --- | ---: | ---: | ---: |
| 50% | 6 | 7 | 32 |
| 30% | 1 | 15 | 45 |

Lowering the threshold caught five additional cases at the cost of eight additional false alarms. The workload rose by 13 inspections. These results describe the bundled example only. The appropriate threshold depends on the costs of missed cases and unnecessary reviews.

### Sensitivity to the split

Across **30 stratified 80/20 splits** of the same synthetic dataset, lowering the threshold from 50% to 30% reduced median misses from **6 to 3** and raised median false alarms from **4 to 10**. All 30 splits showed this trade-off. The default split above shows a larger drop in misses.

<details>
<summary>Reproduce the 30 splits</summary>

Run the following Python code from the repository root after installing the core dependencies. Only the split seed changes (0–29). Each split fits a fresh 120-tree random forest with seed 42, then evaluates both thresholds on the same 120 held-out rows. The medians are computed separately at each threshold. These holdouts overlap, so the result measures sensitivity to the split on this dataset.

```python
from statistics import median

from sklearn.model_selection import train_test_split

from automl.data import example
from automl.models import Plan, pipeline

data = example("Classification")
X, y = data.drop(columns="inspection"), data["inspection"]
plan = Plan("Classification", ("Random forest",), "inspection")
counts = {0.50: [], 0.30: []}

for seed in range(30):
    X_fit, X_test, y_fit, y_test = train_test_split(
        X, y, test_size=120, stratify=y, random_state=seed
    )
    model = pipeline("Random forest", plan, X_fit, y_fit).fit(X_fit, y_fit)
    positive = y_test.to_numpy() == "Review"
    scores = model.predict_proba(X_test)[:, list(model.classes_).index("Review")]
    for cutoff, rows in counts.items():
        flagged = scores >= cutoff
        rows.append((int((positive & ~flagged).sum()), int((~positive & flagged).sum())))

for cutoff, rows in counts.items():
    misses, alarms = zip(*rows, strict=True)
    print(f"{cutoff:.0%}   misses {median(misses):g}   false alarms {median(alarms):g}")
```

</details>

![Inspection view with per-material miss rates, the threshold trade-off and the scored rows at 50%](screenshots/inspection.png)

## How questions use the graph

- Click a node, zoom, pan or drag a node. Solid arrows link the fitted pipeline to its outcomes and example rows. Dashed arrows show the holdout used for scoring. The graph shows up to three models, four groups and two example rows per group. Counts use every scored row. You can request another scored row by its one-based **Clean row** number.
- Questions in English or Chinese about rates, counts, thresholds and row IDs use deterministic queries over the current run. Other questions use character n-gram TF-IDF to find relevant node text. A recursive DuckDB query follows upstream links and retrieves immediate supporting nodes. Open **Evidence** to check the facts used for a response. The graph describes associations and decisions. It does not establish causes.
- Chat keeps the last eight questions in the current session. **Reset graph and chat** clears the selection, scenario and history. Changing the data or training plan clears the old run. Graph and Inspect use Streamlit fragments so interactions reuse the fitted models.
- **Optional local RAG** adds a generated explanation after the computed answer. Start Ollama with an installed local model, set `AUTOML_OLLAMA_MODEL` to its name in the app environment and restart Streamlit. A question, its computed result and up to eight graph facts go to `127.0.0.1:11434/api/chat` on the Streamlit host. Use a local-only model and check your server configuration before using sensitive data. The app never executes model-generated SQL. Without this setting the app uses retrieval and computed answers only. If the service is unavailable, the computed answer remains visible.

## Use your data

| Stage | What you can do |
| --- | --- |
| Source | Select a task, upload UTF-8 CSV or a flat Parquet file, inspect columns or download a task-specific sample. |
| Prepare | Exclude identifiers and features that would reveal the answer. Choose how to handle missing data and duplicates. Open **Explore** to compare variables. |
| Train | Choose a target, models and training settings in the sidebar. Select **Run comparison** to fit. Open **Train** for the leaderboard and diagnostics. |
| Graph | Follow a decision, switch the focused model or ask about a group or individual case. |
| Inspect | Simulate a threshold, regression tolerance or cluster selection. Select a group and export the filtered scenario. |
| Export | Download the fitted pipeline, original scored rows with inputs, and run settings with package versions. |

The input limit is 10 MiB, 50,000 rows and 150 columns. Use unique, nonempty headers. Blank CSV fields represent missing values. Literal strings such as `NA` remain categories. Parquet supports flat numeric, boolean and string columns, with a 64 MiB uncompressed limit. Use only trusted files. Training costs depend on the estimator and feature expansion. Hierarchical clustering is limited to 5,000 rows.

[Explore the sample](screenshots/explore.png) · [View the leaderboard](screenshots/comparison.png)

## Evaluation

The [600-row dataset](data/machining.csv) comes from a [generator](data/generate.py) with seed 42. Six inputs describe material, spindle speed, feed, tool wear, vibration and coolant temperature. Twelve temperature values are missing. A simulated roughness above 1.5 µm triggers review. Each task excludes the other outputs to avoid leaking the answer.

| Task | Ranking | Diagnostic |
| --- | --- | --- |
| Classification | Macro F1, higher is better | Confusion matrix, misses and false alarms for the selected class |
| Regression | MAE, lower is better | Observed vs. predicted values and absolute errors above a tolerance |
| Clustering | Silhouette, higher is better | Fitted assignments and selected cluster share |

All supervised models share a seeded split. Classification uses stratification and macro averages. Each pipeline learns median imputation and scaling for numbers, and mode imputation and one-hot encoding for categories, on training rows. Optional PCA runs after encoding. Random over- or undersampling and numeric-only SMOTEENN apply only to training rows. Clustering uses all fitted rows. Silhouette is measured in the fitted feature space on up to 3,000 seeded rows.

**Train** scores use the estimator’s original predictions. For binary models with probabilities, **Graph** and **Inspect** flag a case when the selected class probability meets or exceeds the threshold. A tie can differ from the estimator’s default decision. Other classifiers use their original labels. Group rates use actual positives for missed cases and all group members for regression and clustering. Continuous features are grouped into up to four quantile bins. Missing values form their own group.

A single holdout supports exploration. Reserve an independent test set when selecting models or thresholds. Use a group-aware or chronological split outside this app for repeated measurements of the same part or time-ordered data.

## Reuse a model

Download the **Random forest** pipeline from the example, save it as `random_forest.joblib` in the project root and use the same Python environment. Only load trusted joblib files.

```python
import joblib
import pandas as pd

model = joblib.load("random_forest.joblib")
rows = pd.read_csv("data/machining.csv", keep_default_na=False, na_values=[""])
features = rows.loc[:, model.feature_names_in_].head(5)
print(model.predict(features))
```

The pipeline includes fitted preprocessing and the estimator. Supply compatible feature types and apply any row filtering yourself. Simulation settings leave the exported model unchanged. Hierarchical clustering exports fitted assignments only. Treat models, scored rows and run settings as private when the input is sensitive.

## Implementation and tests

| Location | Responsibility |
| --- | --- |
| [main.py](main.py), [ui.py](automl/ui.py) and [scenario.py](automl/scenario.py) | Navigation, session state, shared decisions and downloads |
| [data.py](automl/data.py), [models.py](automl/models.py) and [experiment.py](automl/experiment.py) | Input validation, fitting, comparison and serialization |
| [analysis.py](automl/analysis.py) and [inspect_ui.py](automl/inspect_ui.py) | Parameterized DuckDB queries, group diagnostics and threshold curves |
| [graph.py](automl/graph.py), [graph_ui.py](automl/graph_ui.py) and [retrieval.py](automl/retrieval.py) | ECharts network, evidence traversal, question routing and optional local generation |
| [charts.py](automl/charts.py) | Data exploration and model diagnostics |
| [Tests](tests) and [GitHub Actions](.github/workflows/ci.yml) | Python 3.11–3.13 and an additional Python 3.12 run with optional boosters |

```bash
python -m pip install -r requirements-dev.txt
python -m pip check
ruff check .
ruff format --check .
python -m pytest -q
```

Tests compare SQL aggregates against raw predictions, trace row IDs, verify holdout isolation and exercise Streamlit callbacks, Parquet round trips and exports. The optional Ollama integration has been tested only with a mock HTTP service.

## Project history and licensing

The [original source](https://github.com/cloris-lin/automl_webapp/blob/a328560151d8cc4d111b3d802262be1bc3fbfa03/main.py) credits Youssef Chafiqui. This revision adds the modular training pipeline, synthetic example, graph exploration, DuckDB diagnostics and tests. All screenshots in this release show the rebuilt app. The original repository snapshot did not include a license. No new license is asserted for the original contributors’ work.
