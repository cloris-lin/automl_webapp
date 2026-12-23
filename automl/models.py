"""Factories for independent, exportable scikit-learn compatible pipelines."""

from dataclasses import dataclass
from importlib.util import find_spec

from imblearn.combine import SMOTEENN
from imblearn.over_sampling import SMOTE, RandomOverSampler
from imblearn.pipeline import Pipeline
from imblearn.under_sampling import RandomUnderSampler
from sklearn.cluster import AgglomerativeClustering, KMeans
from sklearn.compose import ColumnTransformer
from sklearn.decomposition import PCA
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.multiclass import OneVsRestClassifier
from sklearn.neighbors import KNeighborsClassifier, KNeighborsRegressor
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.svm import SVC, SVR

SEED = 42
BOOSTERS = {"XGBoost": "xgboost", "CatBoost": "catboost"}
SAMPLERS = ("None", "Oversample", "Undersample", "SMOTEENN")
MAX_CATEGORIES = 48


@dataclass(frozen=True)
class Plan:
    task: str
    models: tuple[str, ...]
    target: str | None = None
    test_percent: int = 20
    sampler: str = "None"
    components: int = 0
    iterations: int = 1000
    forest_trees: int = 120
    xgb_trees: int = 100
    cat_trees: int = 100
    neighbors: int = 5
    kernel: str = "rbf"
    penalty: float = 1.0
    clusters: int = 3
    linkage: str = "ward"


def available(task):
    if task == "Clustering":
        return ["K-Means", "Hierarchical"]
    linear = "Logistic regression" if task == "Classification" else "Linear regression"
    extra = [name for name, module in BOOSTERS.items() if find_spec(module)]
    return [linear, "Random forest", "KNN", "SVM", *extra]


def estimator(name, plan):
    classification = plan.task == "Classification"
    if name == "Logistic regression":
        return LogisticRegression(max_iter=plan.iterations, random_state=SEED)
    if name == "Linear regression":
        return LinearRegression()
    if name == "Random forest":
        cls = RandomForestClassifier if classification else RandomForestRegressor
        return cls(n_estimators=plan.forest_trees, random_state=SEED, n_jobs=1)
    if name == "KNN":
        cls = KNeighborsClassifier if classification else KNeighborsRegressor
        return cls(n_neighbors=plan.neighbors)
    if name == "SVM":
        cls = SVC if classification else SVR
        return cls(kernel=plan.kernel, C=plan.penalty)
    if name == "K-Means":
        return KMeans(n_clusters=plan.clusters, random_state=SEED, n_init=10)
    if name == "Hierarchical":
        return AgglomerativeClustering(n_clusters=plan.clusters, linkage=plan.linkage)
    if name == "XGBoost":
        from xgboost import XGBClassifier, XGBRegressor

        opts = dict(n_estimators=plan.xgb_trees, random_state=SEED, n_jobs=1)
        # XGBClassifier expects zero-based labels. The wrapper restores the input labels.
        return (
            OneVsRestClassifier(XGBClassifier(**opts)) if classification else XGBRegressor(**opts)
        )
    if name == "CatBoost":
        from catboost import CatBoostClassifier, CatBoostRegressor

        cls = CatBoostClassifier if classification else CatBoostRegressor
        return cls(
            iterations=plan.cat_trees,
            random_seed=SEED,
            verbose=False,
            allow_writing_files=False,
            thread_count=1,
        )
    raise ValueError(f"Unknown model: {name}")


def pipeline(name, plan, train_x, train_y):
    numeric = train_x.select_dtypes(include=["number", "bool"]).columns.tolist()
    categorical = [col for col in train_x if col not in numeric]
    width = len(numeric) + sum(min(MAX_CATEGORIES, train_x[c].nunique()) for c in categorical)
    if plan.components and not 1 <= plan.components <= min(len(train_x), width):
        raise ValueError(f"Use at most {min(len(train_x), width)} PCA components.")
    rows = len(train_x)
    if plan.sampler != "None":
        counts = train_y.value_counts()
        if plan.sampler in ("Oversample", "SMOTEENN"):
            rows = int(counts.max()) * len(counts)
    if rows * width > 8_000_000:
        raise ValueError("Select fewer features or rows to reduce the encoded matrix size.")
    number_steps = Pipeline(
        [
            ("impute", SimpleImputer(strategy="median")),
            ("scale", StandardScaler()),
        ]
    )
    category_steps = Pipeline(
        [
            ("impute", SimpleImputer(strategy="most_frequent")),
            (
                "encode",
                OneHotEncoder(
                    handle_unknown="ignore", max_categories=MAX_CATEGORIES, sparse_output=False
                ),
            ),
        ]
    )
    features = ColumnTransformer(
        [
            ("numeric", number_steps, numeric),
            ("categorical", category_steps, categorical),
        ]
    )
    steps = [("features", features)]
    if plan.components:
        steps.append(("pca", PCA(n_components=plan.components, random_state=SEED)))
    if plan.sampler == "Oversample":
        steps.append(("balance", RandomOverSampler(random_state=SEED)))
    elif plan.sampler == "Undersample":
        steps.append(("balance", RandomUnderSampler(random_state=SEED)))
    elif plan.sampler == "SMOTEENN":
        if categorical:
            raise ValueError(
                "SMOTEENN requires numeric inputs here. Use random sampling for categories."
            )
        minority = int(train_y.value_counts().min())
        if minority < 2:
            raise ValueError("SMOTEENN needs two training rows per class. Try oversampling.")
        smote = SMOTE(k_neighbors=min(5, minority - 1), random_state=SEED)
        steps.append(("balance", SMOTEENN(smote=smote, random_state=SEED)))
    return Pipeline([*steps, ("model", estimator(name, plan))])
