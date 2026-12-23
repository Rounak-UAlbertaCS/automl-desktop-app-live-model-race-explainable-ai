from itertools import combinations
from math import factorial

import numpy as np
import pandas as pd
import pytest
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.tree import DecisionTreeClassifier

from automl_studio.models import BASELINE, build, candidates, detect_task, useful_columns
from automl_studio.race import Race, corrected_t_test
from automl_studio.samples import SAMPLES, diabetes, wine
from automl_studio.shapley import shapley_values
from automl_studio.storage import load, predict, save


def mixed_table(rows=240, seed=0):
    rng = np.random.default_rng(seed)
    table = pd.DataFrame({"size": rng.normal(size=rows), "noise": rng.normal(size=rows), "city": rng.choice(["Edmonton", "Calgary"], rows),
                          "id": [f"row-{i}" for i in range(rows)], "constant": 1})
    table["sold"] = np.where(table["size"] + (table["city"] == "Calgary") + rng.normal(0, 0.3, rows) > 0.5, "yes", "no")
    table.loc[::17, "size"] = np.nan
    table.loc[::23, "city"] = None
    return table


def test_task_detection():
    assert detect_task(pd.Series(["a", "b"])) == "classification"
    assert detect_task(pd.Series([0, 1, 1, 0])) == "classification"
    assert detect_task(pd.Series(np.linspace(0, 1, 5))) == "regression"
    assert detect_task(pd.Series(range(100))) == "regression"


def test_ids_and_constants_are_skipped():
    assert useful_columns(mixed_table().drop(columns="sold")) == ["size", "noise", "city"]


@pytest.mark.parametrize("task, sample", [("classification", wine), ("regression", diabetes)])
def test_every_model_trains(task, sample):
    data, target = sample()
    x, y = data.drop(columns=target), data[target]
    assert len(candidates(task)) == 9
    for name, model in candidates(task).items():
        assert len(build(x, model).fit(x, y).predict(x)) == len(x), name


def small_race(**options):
    good, bad = LogisticRegression(), DecisionTreeClassifier(max_depth=1, max_features=1, random_state=0)
    return Race(mixed_table(), "sold", models={BASELINE: candidates("classification")[BASELINE], "good": good, "bad": bad}, **options)


def test_clearly_worse_model_is_dropped_and_leader_survives():
    race = small_race()
    list(race.run())
    assert race.leader() == "good" and "bad" in race.dropped and race.dropped["bad"] >= race.warm_up
    assert race.fits < 3 * race.rounds
    race.finish()
    assert race.test_score > race.baseline_score


def test_without_elimination_all_models_run_every_round():
    race = small_race(eliminate=False, repeats=1)
    list(race.run())
    assert race.fits == 3 * race.rounds and not race.dropped


def test_test_rows_never_enter_the_race():
    race = small_race()
    assert not set(race.x_train.index) & set(race.x_test.index)


def test_race_can_be_stopped():
    race = small_race()
    assert list(race.run(stop=lambda: race.fits >= 4)) == [1]


def test_correction_is_more_careful_than_a_plain_t_test():
    from scipy import stats
    gap = np.random.default_rng(0).normal(0.5, 1, 20)
    assert corrected_t_test(gap, 0.2) > stats.ttest_1samp(gap, 0, alternative="greater").pvalue


def test_shapley_adds_up_and_matches_a_linear_model():
    rng = np.random.default_rng(0)
    x = pd.DataFrame(rng.normal(size=(200, 4)), columns=list("abcd"))
    model = LinearRegression().fit(x, x @ [3, -2, 1, 0])
    values, base = shapley_values(model.predict, x.iloc[:5], x, orders=400)
    np.testing.assert_allclose(base + values.sum(axis=1), model.predict(x.iloc[:5]))
    np.testing.assert_allclose(values, (x.iloc[:5] - x.mean()) * model.coef_, atol=0.45)


def test_shapley_matches_exact_enumeration_with_interactions():
    x, background = pd.DataFrame([[1.0, 2.0, 3.0]], columns=list("abc")), pd.DataFrame([[0.0, 0.0, 0.0]], columns=list("abc"))
    f = lambda t: (t["a"] * t["b"] + t["c"] * t["a"] ** 2).to_numpy()

    def value(subset):
        return f(x.assign(**{c: 0.0 for c in x if c not in subset}))[0]
    exact = [sum(factorial(len(s)) * factorial(2 - len(s)) / 6 * (value({*s, j}) - value(set(s)))
                 for n in range(3) for s in combinations([c for c in "abc" if c != j], n)) for j in "abc"]
    values, _ = shapley_values(f, x, background, orders=3000)
    np.testing.assert_allclose(values[0], exact, atol=0.06)


def test_save_and_predict_new_file(tmp_path):
    race = small_race(repeats=1)
    list(race.run())
    race.finish()
    save(race, tmp_path / "m.joblib")
    new = mixed_table(30, seed=5).drop(columns="sold")
    new.loc[0, "city"] = "Toronto"  # a value never seen in training
    out = predict(load(tmp_path / "m.joblib"), new)
    assert set(out["predicted_sold"]) <= {"yes", "no"} and out["confidence"].between(0.5, 1).all()
    with pytest.raises(ValueError, match="size"):
        predict(load(tmp_path / "m.joblib"), new.drop(columns="size"))


def test_samples_load():
    for make in SAMPLES.values():
        data, target = make()
        assert target in data and len(data) > 100


def test_line_names_do_not_overlap_and_keep_their_order():
    from automl_studio.app import spread
    heights = [0.95, 0.951, 0.952, 0.90, 0.95]
    moved = spread(heights, 0.01)
    assert np.diff(np.sort(moved)).min() > 0.0099
    assert moved[3] == 0.90 and moved[0] < moved[1] < moved[2]
