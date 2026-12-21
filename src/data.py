import numpy as np
import pandas as pd
from sklearn.datasets import fetch_openml
from sklearn.model_selection import train_test_split


def load_credit_g() -> tuple[pd.DataFrame, pd.Series]:
    """Load German Credit, with good credit encoded as the positive class."""
    dataset = fetch_openml("credit-g", version=1, as_frame=True, cache=False)
    X = dataset.data.copy()
    categorical = X.select_dtypes(include=["category", "object", "string"]).columns
    for column in categorical:
        X[column] = X[column].astype("string").fillna("missing").astype(str)

    status = X["personal_status"]
    sex = status.str.extract(r"^(female|male)(?:\s|$)", expand=False)
    if sex.isna().any():
        raise ValueError(f"Unknown personal_status values: {status[sex.isna()].unique()}")
    X["sex"] = sex

    y = dataset.target.map({"good": 1, "bad": 0})
    if y.isna().any():
        raise ValueError("Unknown credit-g target value")
    return X, y.astype(int)


def split_train_reference(
    X: pd.DataFrame,
    y: pd.Series,
    test_size: float = 0.30,
    random_state: int = 42,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series]:
    return train_test_split(
        X, y, test_size=test_size, random_state=random_state, stratify=y
    )


def simulate_drift(
    X_ref: pd.DataFrame,
    y_ref: pd.Series,
    age_shift: int = 5,
    bad_ratio: float = 0.60,
    random_state: int = 42,
) -> tuple[pd.DataFrame, pd.Series]:
    """Resample each class and increase every sampled customer's age."""
    rng = np.random.default_rng(random_state)
    targets = y_ref.to_numpy()
    bad_count = round(len(y_ref) * bad_ratio)
    good_count = len(y_ref) - bad_count
    good = np.flatnonzero(targets == 1)
    bad = np.flatnonzero(targets == 0)
    indices = np.concatenate([
        rng.choice(good, size=good_count, replace=good_count > len(good)),
        rng.choice(bad, size=bad_count, replace=bad_count > len(bad)),
    ])
    rng.shuffle(indices)
    X_cur = X_ref.iloc[indices].reset_index(drop=True)
    y_cur = y_ref.iloc[indices].reset_index(drop=True)
    X_cur["age"] += age_shift
    return X_cur, y_cur
