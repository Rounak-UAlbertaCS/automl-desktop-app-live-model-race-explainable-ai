"""The race: every round tests all remaining models on the same fold and drops those that are clearly worse."""
import time
import warnings
from collections.abc import Callable, Iterator
from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.base import clone
from sklearn.exceptions import ConvergenceWarning
from sklearn.metrics import balanced_accuracy_score, r2_score
from sklearn.model_selection import RepeatedKFold, RepeatedStratifiedKFold, train_test_split

from .models import BASELINE, build, candidates, detect_task, useful_columns

METRIC = {"classification": ("balanced accuracy", balanced_accuracy_score), "regression": ("R²", r2_score)}


def corrected_t_test(difference: np.ndarray, test_share: float) -> float:
    """One-sided p-value that the mean difference is above zero (Nadeau and Bengio, 2003).

    Folds share training rows, so an ordinary t-test is far too confident. The correction widens the variance.
    """
    n, mean, variance = len(difference), difference.mean(), difference.var(ddof=1)
    if variance == 0:
        return 0.0 if mean > 0 else 1.0
    t = mean / np.sqrt(variance * (1 / n + test_share / (1 - test_share)))
    return float(stats.t.sf(t, n - 1))


@dataclass
class Race:
    data: pd.DataFrame
    target: str
    folds: int = 5
    repeats: int = 4
    warm_up: int = 5          # rounds before any model can be dropped
    alpha: float = 0.05
    eliminate: bool = True
    seed: int = 0
    models: dict | None = None
    scores: dict[str, list[float]] = field(default_factory=dict)
    dropped: dict[str, int] = field(default_factory=dict)
    fits: int = 0
    seconds: float = 0.0

    def __post_init__(self):
        table = self.data.dropna(subset=[self.target])
        self.y, x = table[self.target], table.drop(columns=self.target)
        self.x = x[useful_columns(x)]
        if self.x.empty:
            raise ValueError("No usable input columns.")
        self.task = detect_task(self.y)
        self.metric_name, self.metric = METRIC[self.task]
        classes = self.y.value_counts() if self.task == "classification" else None
        if classes is not None and (len(classes) < 2 or classes.min() < self.folds + 2):
            raise ValueError(f"Every class needs at least {self.folds + 2} rows, and there must be two classes.")
        # the final test rows are put aside before the race and used once
        self.x_train, self.x_test, self.y_train, self.y_test = train_test_split(
            self.x, self.y, test_size=0.2, random_state=self.seed, stratify=self.y if classes is not None else None)
        self.models = self.models or candidates(self.task, self.seed)
        self.scores = {name: [] for name in self.models}
        self.rounds = self.folds * self.repeats

    def run(self, stop: Callable[[], bool] = lambda: False) -> Iterator[int]:
        """Yield the round number after each round, so a window or a script can show progress."""
        splitter = RepeatedStratifiedKFold if self.task == "classification" else RepeatedKFold
        splits = splitter(n_splits=self.folds, n_repeats=self.repeats, random_state=self.seed)
        started = time.perf_counter()
        for number, (train, test) in enumerate(splits.split(self.x_train, self.y_train), start=1):
            for name in self.active():
                if stop():
                    return
                model = build(self.x_train, clone(self.models[name]))
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore", ConvergenceWarning)
                    model.fit(self.x_train.iloc[train], self.y_train.iloc[train])
                self.scores[name].append(self.metric(self.y_train.iloc[test], model.predict(self.x_train.iloc[test])))
                self.fits += 1
            if self.eliminate and self.warm_up <= number < self.rounds:
                for name in self.clearly_worse():
                    self.dropped[name] = number
            self.seconds = time.perf_counter() - started
            yield number

    def active(self) -> list[str]:
        return [name for name in self.models if name not in self.dropped]

    def leader(self) -> str:
        return max((n for n in self.active() if n != BASELINE and self.scores[n]), key=lambda n: np.mean(self.scores[n]))

    def p_worse(self, name: str) -> float:
        """Corrected p-value that `name` is worse than the current leader, on the rounds both have run."""
        rounds = min(len(self.scores[name]), len(self.scores[self.leader()]))
        gap = np.array(self.scores[self.leader()][:rounds]) - np.array(self.scores[name][:rounds])
        return corrected_t_test(gap, 1 / self.folds) if rounds > 1 else 1.0

    def clearly_worse(self) -> list[str]:
        """Bonferroni over all models, because each round makes many comparisons."""
        rivals = [n for n in self.active() if n not in (self.leader(), BASELINE)]
        return [n for n in rivals if self.p_worse(n) < self.alpha / max(1, len(self.models) - 2)]

    def table(self) -> pd.DataFrame:
        best, rows = self.leader(), []
        for name, values in self.scores.items():
            if values:
                p = self.p_worse(name) if name != best else 1.0
                status = "leader" if name == best else "reference" if name == BASELINE else \
                    f"dropped in round {self.dropped[name]}" if name in self.dropped else "tied with leader" if p >= self.alpha else "behind"
                rows.append({"model": name, "score": np.mean(values), "spread": np.std(values), "rounds": len(values), "status": status})
        return pd.DataFrame(rows).sort_values("score", ascending=False, ignore_index=True)

    def finish(self, name: str | None = None):
        """Refit one model on all training rows and score it once on the untouched test rows."""
        name = name or self.leader()
        self.winner_name = name
        self.winner = build(self.x_train, clone(self.models[name])).fit(self.x_train, self.y_train)
        baseline = build(self.x_train, clone(self.models[BASELINE])).fit(self.x_train, self.y_train)
        self.test_score = float(self.metric(self.y_test, self.winner.predict(self.x_test)))
        self.baseline_score = float(self.metric(self.y_test, baseline.predict(self.x_test)))
        return self.winner
