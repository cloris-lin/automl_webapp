# AutoML Web App

Compare tabular models on the same data split, inspect their errors and download a fitted pipeline. The app opens with a local machining example. Switch tasks to predict an inspection decision, estimate surface roughness or group similar operating conditions.

![Classification results for the synthetic machining sample, including the shared split and confusion matrix](screenshots/comparison.png)

## Run locally

Use Python 3.11–3.13. On Windows, double-click **start.bat**. From a terminal, run the following command in the project directory.

```bash
python start.py
```

The launcher creates a project-local virtual environment, installs the core packages and starts Streamlit on [localhost](http://127.0.0.1:8501). The first run requires internet access. Subsequent launches reuse the environment. The app reads the sample from disk.

If you already manage a Python environment, use these commands instead.

```bash
python -m pip install -r requirements.txt
python -m streamlit run main.py
```

For XGBoost and CatBoost, install `requirements-boost.txt` in the environment that runs Streamlit and restart the app. With the launcher, use `.venv\Scripts\python.exe -m pip install -r requirements-boost.txt` on Windows or `.venv/bin/python -m pip install -r requirements-boost.txt` on macOS and Linux.

## Read the example

The included [600-row CSV](data/machining.csv) is synthetic. The [generator](data/generate.py) uses seed 42. Six measurements describe material, spindle speed, feed, tool wear, vibration and coolant temperature. Twelve temperature values are blank to exercise imputation.

| Task | Question | Ranking | Diagnostic |
| --- | --- | --- | --- |
| Classification | Which parts need another inspection? | Macro F1, higher is better | Confusion matrix with actual labels on rows |
| Regression | What is the surface roughness in µm? | MAE, lower is better | Observed vs. predicted values |
| Clustering | Which runs have similar operating conditions? | Silhouette, higher is better | Group sizes and per-row assignments |

The example marks a part for review when its simulated roughness exceeds 1.5 µm. **That threshold only defines the demo.** The app removes roughness for classification, removes the inspection decision for regression and removes both for clustering. To get a CSV for a specific task, choose **Data summary → Download sample CSV**.

In the run pictured above, random forest flagged 25 of 31 parts that needed review and missed six. It also flagged seven of the 89 parts that passed. Those counts make the inspection trade-off visible alongside the 89.2% accuracy. The example describes this synthetic split only.

## Compare models on your data

1. Select a task, then **Dataset → Upload CSV**. Use a UTF-8 file with unique headers. Empty fields represent missing values. Literal strings such as `NA` remain categories.
2. Under **Clean data**, exclude identifiers and columns that would reveal the outcome. You can drop incomplete rows, remove columns with missing data or remove duplicates. The preview updates from the original file each time.
3. Choose the target and models. **Training settings** controls the split, class balancing, PCA and model parameters. Choose **Run comparison**.
4. Select any fitted model to inspect its errors. Download the pipeline, the scores or the run settings. Editing the data or training setup clears stale results.

![Exploration view showing value counts and the relationship between two process variables](screenshots/explore.png)

## How fitting works

- Classification and regression share one seeded split across all selected models. Classification uses stratification and macro averages for precision, recall and F1. Regression retains the target's original units.
- Each model fits its own preprocessing pipeline on training rows. Numeric inputs use median imputation and standard scaling. Categorical inputs use mode imputation and one-hot encoding with up to 48 groups per column. Unseen categories are ignored.
- Optional PCA runs after encoding. Random over- or undersampling and numeric-only SMOTEENN apply to classification training rows. The holdout keeps its original class distribution.
- Compare logistic or linear regression, random forest, SVM and KNN. Optional XGBoost classification uses one-vs-rest to retain the original labels. CatBoost also supports both supervised tasks.
- K-Means and agglomerative clustering use all selected rows. Silhouette is computed in the fitted feature space on at most 3,000 seeded rows. The hierarchical model exports assignments for fitted rows only. K-Means also predicts new rows.

A single holdout supports exploratory comparison. Reserve an independent final test set if the ranking influences model selection. For repeated measurements from the same part, or time-ordered data, use a group-aware or chronological split outside this app.

## Reuse a model

Download **Random forest** from the default example, place the file in the project root and run the following in the same environment. Only load model files you trust. The settings JSON records package versions and required columns.

```python
import joblib
import pandas as pd

model = joblib.load("random_forest.joblib")
rows = pd.read_csv("data/machining.csv", keep_default_na=False, na_values=[""])
features = rows.loc[:, model.feature_names_in_].head(5)
print(model.predict(features))
```

The exported pipeline contains imputation, encoding, scaling, optional PCA and the estimator. Provide the retained feature names and compatible types. Apply any row filtering yourself. A joblib model can contain information from its training data. Treat model files as private when the input is private.

## Project structure

| Location | Responsibility |
| --- | --- |
| [main.py](main.py) and [automl/ui.py](automl/ui.py) | Streamlit entry point, inputs, session state and downloads |
| [automl/data.py](automl/data.py) | CSV validation, task-specific sample and cleaning |
| [automl/models.py](automl/models.py) | Parameters, preprocessing, samplers and estimator factories |
| [automl/experiment.py](automl/experiment.py) | Splitting, fitting, metrics, ranking and serialization |
| [automl/charts.py](automl/charts.py) | Model diagnostics and data exploration |
| [tests](tests) and [CI](.github/workflows/ci.yml) | Pipeline, export and Streamlit interaction tests |

The app targets small tabular datasets. Input limits are 10 MiB, 50,000 rows and 150 columns. Hierarchical clustering is limited to 5,000 rows. The app checks the estimated size of the expanded feature matrix before fitting. Training costs still depend on the estimator and parameters.

## Development

Run these commands inside an activated development environment. The optional booster packages enable four additional model tests.

```bash
python -m pip install -r requirements-dev.txt
python -m pip check
ruff check .
ruff format --check .
python -m pytest -q
```

Tests cover held-out categories, training-only imputation and PCA, class balancing, targets outside the last column, model order, unknown categories, serialization and replacing a CSV with another file of the same name.

## Project history and licensing

The [original interface](https://github.com/cloris-lin/automl_webapp/blob/51b592c080b3a14e137112920f49bea7fa4e11cb/main.py) credits Youssef CHAFIQUI. This revision adds the modular training pipeline, synthetic example, export workflow and tests. The screenshots above come from this revision. The earlier repository snapshot did not include a license. No new license is asserted for the original contributors' work.
