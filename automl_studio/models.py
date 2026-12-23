"""The competing models and the shared preprocessing."""
import numpy as np
import pandas as pd
from sklearn import ensemble, linear_model, neighbors, neural_network, svm, tree
from sklearn.compose import ColumnTransformer, TransformedTargetRegressor
from sklearn.dummy import DummyClassifier, DummyRegressor
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline, make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

BASELINE = "Baseline"


def detect_task(y: pd.Series) -> str:
    """Text, true/false and small sets of whole numbers are classes; everything else is a number to predict."""
    if not pd.api.types.is_numeric_dtype(y) or pd.api.types.is_bool_dtype(y):
        return "classification"
    values = y.dropna()
    return "classification" if values.nunique() <= 10 and (values == values.round()).all() else "regression"


def useful_columns(x: pd.DataFrame) -> list[str]:
    """Skip constant columns and text columns that are different in almost every row (names, IDs)."""
    keep = []
    for name in x:
        distinct = x[name].nunique()
        is_text = not pd.api.types.is_numeric_dtype(x[name])
        if distinct > 1 and not (is_text and distinct > 0.9 * x[name].notna().sum()):
            keep.append(name)
    return keep


def preprocessing(x: pd.DataFrame) -> ColumnTransformer:
    numeric = [c for c in x if pd.api.types.is_numeric_dtype(x[c]) and not pd.api.types.is_bool_dtype(x[c])]
    other = [c for c in x if c not in numeric]
    encode = OneHotEncoder(handle_unknown="infrequent_if_exist", max_categories=20, sparse_output=False)
    return ColumnTransformer([("numeric", make_pipeline(SimpleImputer(strategy="median"), StandardScaler()), numeric),
                              ("category", make_pipeline(SimpleImputer(strategy="most_frequent"), encode), other)])


def candidates(task: str, seed: int = 0) -> dict:
    if task == "classification":
        return {
            BASELINE: DummyClassifier(strategy="most_frequent"),
            "Decision tree": tree.DecisionTreeClassifier(min_samples_leaf=5, random_state=seed),
            "Random forest": ensemble.RandomForestClassifier(200, random_state=seed),
            "Gradient boosting": ensemble.GradientBoostingClassifier(random_state=seed),
            "Histogram boosting": ensemble.HistGradientBoostingClassifier(max_iter=100, random_state=seed),
            "AdaBoost": ensemble.AdaBoostClassifier(random_state=seed),
            "K nearest neighbours": neighbors.KNeighborsClassifier(7),
            "Neural network": neural_network.MLPClassifier(hidden_layer_sizes=(64,), early_stopping=True, max_iter=300, random_state=seed),
            "Support vector machine": svm.SVC(class_weight="balanced", random_state=seed),
        }
    scaled = lambda model: TransformedTargetRegressor(model, transformer=StandardScaler())
    return {
        BASELINE: DummyRegressor(),
        "Linear regression": linear_model.LinearRegression(),
        "Ridge": linear_model.RidgeCV(np.logspace(-2, 3, 12)),
        "Lasso": linear_model.LassoCV(cv=3, random_state=seed),
        "Bayesian ridge": linear_model.BayesianRidge(),
        "Decision tree": tree.DecisionTreeRegressor(min_samples_leaf=5, random_state=seed),
        "Random forest": ensemble.RandomForestRegressor(200, random_state=seed),
        "Support vector machine": scaled(svm.SVR()),
        "Neural network": scaled(neural_network.MLPRegressor(hidden_layer_sizes=(64,), early_stopping=True, max_iter=500, random_state=seed)),
    }


def build(x: pd.DataFrame, model) -> Pipeline:
    """Preprocessing sits inside the pipeline, so it only ever learns from training rows."""
    return Pipeline([("prepare", preprocessing(x)), ("model", model)])
