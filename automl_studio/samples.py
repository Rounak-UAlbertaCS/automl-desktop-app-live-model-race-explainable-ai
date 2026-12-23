"""Small public datasets that ship with scikit-learn, for trying the app without a file."""
import pandas as pd
from sklearn import datasets


def breast_cancer() -> tuple[pd.DataFrame, str]:
    raw = datasets.load_breast_cancer(as_frame=True)
    return raw.data.assign(diagnosis=raw.target.map(dict(enumerate(raw.target_names)))), "diagnosis"


def wine() -> tuple[pd.DataFrame, str]:
    raw = datasets.load_wine(as_frame=True)
    return raw.data.assign(cultivar=raw.target.map({0: "A", 1: "B", 2: "C"})), "cultivar"


def diabetes() -> tuple[pd.DataFrame, str]:
    raw = datasets.load_diabetes(as_frame=True, scaled=False)
    return raw.data.assign(progression=raw.target), "progression"


SAMPLES = {"Breast cancer (classes)": breast_cancer, "Wine (3 classes)": wine, "Diabetes (number)": diabetes}
