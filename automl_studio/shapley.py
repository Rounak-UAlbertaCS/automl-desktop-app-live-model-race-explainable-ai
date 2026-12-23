"""Shapley values for any model, estimated by sampling (Strumbelj and Kononenko, 2014).

A row's prediction is compared with that of a random background row. The columns are switched from the background
value to the row's own value one at a time, in random order. The average change when a column is switched is its
Shapley value. Each order is also walked backwards, which cancels much of the sampling noise.
"""
from collections.abc import Callable

import numpy as np
import pandas as pd


def output_function(model, x: pd.DataFrame) -> tuple[Callable, str]:
    """What to explain: the number itself, the probability of the last class, or agreement with the predicted class."""
    if not hasattr(model, "classes_"):
        return model.predict, "prediction"
    if hasattr(model, "predict_proba"):
        return lambda rows: model.predict_proba(rows)[:, -1], f"probability of '{model.classes_[-1]}'"
    if len(model.classes_) == 2:
        return model.decision_function, f"score for '{model.classes_[-1]}'"
    return lambda rows: model.decision_function(rows)[:, -1], f"score for '{model.classes_[-1]}'"


def shapley_values(predict: Callable, rows: pd.DataFrame, background: pd.DataFrame, orders: int = 20,
                   seed: int = 0) -> tuple[np.ndarray, np.ndarray]:
    """Return (values, base): `base + values.sum(axis=1)` equals the prediction of each row."""
    rng, count = np.random.default_rng(seed), rows.shape[1]
    values, base = np.zeros((len(rows), count)), np.zeros(len(rows))
    for i in range(len(rows)):
        half = [rng.permutation(count) for _ in range(orders)]
        walks = np.array(half + [order[::-1] for order in half])
        start = np.tile(rng.integers(0, len(background), orders), 2)
        # position of each column in each walk; the column shows the row's own value from step position+1 on
        position = np.argsort(walks, axis=1)
        own = position[:, None, :] < np.arange(count + 1)[None, :, None]
        own = own.reshape(-1, count)
        source = np.repeat(start, count + 1)
        mixed = pd.DataFrame({name: rows[name].iloc[[i] * len(own)].reset_index(drop=True).where(
            pd.Series(own[:, j]), background[name].iloc[source].reset_index(drop=True)) for j, name in enumerate(rows)})
        output = np.asarray(predict(mixed), dtype=float).reshape(len(walks), count + 1)
        change = np.diff(output, axis=1)
        for walk, step in zip(walks, change):
            values[i, walk] += step
        values[i] /= len(walks)
        base[i] = output[:, 0].mean()
    return values, base


def explain(model, x_train: pd.DataFrame, x_test: pd.DataFrame, rows: int = 60, orders: int = 15, seed: int = 0):
    """Average absolute Shapley value of each column over unseen rows, largest first."""
    sample = x_test.sample(min(rows, len(x_test)), random_state=seed)
    predict, meaning = output_function(model, x_train)
    values, _ = shapley_values(predict, sample, x_train, orders, seed)
    return pd.Series(np.abs(values).mean(axis=0), index=x_test.columns).sort_values(ascending=False), values, sample, meaning
