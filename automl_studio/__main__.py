"""`python -m automl_studio` opens the window; add a CSV file and --target to run in the terminal instead."""
import argparse


def main() -> None:
    parser = argparse.ArgumentParser(prog="automl_studio", description=__doc__)
    parser.add_argument("csv", nargs="?", help="table to learn from; leave out to open the window")
    parser.add_argument("--target", help="column to predict")
    parser.add_argument("--save", help="file for the winning model, for example model.joblib")
    args = parser.parse_args()
    if not args.csv:
        from .app import App
        App().mainloop()
        return
    if not args.target:
        parser.error("--target is required with a CSV file")

    import pandas as pd
    from .race import Race
    from .shapley import explain
    from .storage import save

    race = Race(pd.read_csv(args.csv), args.target)
    print(f"{race.task}, {len(race.x_train)} training rows, {race.x.shape[1]} columns")
    for number in race.run():
        print(f"round {number:2d}/{race.rounds}  leader: {race.leader():<24} still racing: {len(race.active()) - 1}")
    race.finish()
    print("\n" + race.table().round(3).to_string(index=False))
    print(f"\n{race.winner_name}: test {race.metric_name} {race.test_score:.3f} (baseline {race.baseline_score:.3f})")
    importance, _, _, meaning = explain(race.winner, race.x_train, race.x_test)
    print(f"\nMean |Shapley value| for the {meaning}\n{importance.head(10).round(4).to_string()}")
    if args.save:
        save(race, args.save)


if __name__ == "__main__":
    main()
