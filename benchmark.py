"""Does dropping weak models early change the answer? Race three public datasets with and without elimination."""
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import pandas as pd

from automl_studio.race import Race
from automl_studio.samples import SAMPLES


def one(job: tuple[str, int]) -> dict:
    name, seed = job
    data, target = SAMPLES[name]()
    out = {"dataset": name, "seed": seed}
    for label, eliminate in (("race", True), ("full", False)):
        race = Race(data, target, eliminate=eliminate, seed=seed)
        list(race.run())
        race.finish()
        out |= {f"{label}_winner": race.winner_name, f"{label}_test": race.test_score, f"{label}_fits": race.fits, f"{label}_seconds": race.seconds,
                "baseline_test": race.baseline_score}
    return out


if __name__ == "__main__":
    seeds = int(sys.argv[1]) if len(sys.argv) > 1 else 5
    with ProcessPoolExecutor(8) as pool:
        table = pd.DataFrame(pool.map(one, [(name, seed) for name in SAMPLES for seed in range(seeds)]))
    Path("results").mkdir(exist_ok=True)
    table.to_csv("results/benchmark.csv", index=False, float_format="%.4f")
    table["same_winner"] = table["race_winner"] == table["full_winner"]
    print(table.drop(columns="seed").groupby("dataset").mean(numeric_only=True).round(3).to_string())
    print(table.groupby("dataset")["full_winner"].agg(lambda s: s.value_counts().to_dict()).to_string())
