# AutoML Desktop App: a live model race that explains its winner

Open a CSV file, choose a column and press Start. Eight models compete in front of you, **weak models are dropped as soon as the
statistics are clear**, and Shapley values show why the winner predicts what it does. No code needed. Built with Python,
tkinter and CustomTkinter.

![Demo: a full race, then the explanation](assets/demo.gif)

*A real run on 569 patients, sped up slightly. The leader is highlighted; a dashed line with ✕ is a model that was dropped.*

## What makes it different

- **Ties are shown as ties.** Most leaderboards name a winner even when the gap is luck. Here, a corrected t-test marks every
  model as *leader*, *tied with leader*, *behind* or *dropped*.
- **It saves work.** Dropped models stop using computer time.
- **Its own Shapley engine.** Written from scratch in about 30 lines, it explains any model in the race. A test checks it
  against the exact formula.
- **The final score is honest.** 20% of the rows are locked away before the race and used once.

![Final ranking after a race](assets/live_race.png)

*Every line carries its own name, and the ranking says which gaps are real.*

![Shapley values of the winner](assets/shapley.png)

*The columns that move the winner's prediction most, measured on rows it never saw.*

## Does dropping models early change the answer?

Three public datasets, five random splits each, with and without early dropping:

| Dataset | Same winner | Model fits saved | Test score | Baseline |
|---|---|---|---|---|
| Breast cancer, 2 classes | 5 of 5 | 14% | 0.956 balanced accuracy | 0.500 |
| Wine, 3 classes | 5 of 5 | 10% | 1.000 balanced accuracy | 0.333 |
| Diabetes, number | 5 of 5 | 9% | 0.417 R² | −0.006 |

**The winner never changed.** The saving is modest, because the test only drops a model when the evidence is strong. The datasets
are small and well known, so expect lower scores on real tables.

## How it works

1. **Prepare.** Numbers or classes? The app decides. It fills gaps, encodes text and skips ID columns. All of this is learned from
   training rows only.
2. **Race.** In each round, all remaining models are tested on the same part of the data, for up to 20 rounds.
3. **Drop.** After round 5, a model leaves if it is clearly worse than the leader. Rounds share training rows, which fools a normal
   t-test, so the variance is corrected (Nadeau and Bengio, 2003), and the limit is adjusted for the number of models.
4. **Explain.** Shapley values are estimated by switching columns on in random order, forwards and backwards
   (Štrumbelj and Kononenko, 2014).
5. **Use it.** Save the winner and predict a new file from the same window.

The race runs in a worker thread that sends messages to the window, so the window stays responsive and Stop works.

**Models.** Classes: decision tree, random forest, two kinds of gradient boosting, AdaBoost, nearest neighbours, neural network,
support vector machine. Numbers: linear, ridge, lasso, Bayesian ridge, decision tree, random forest, support vector machine, neural
network.

## Run it

```bash
pip install -r requirements.txt
python -m automl_studio                                    # opens the window
python -m automl_studio sales.csv --target churned         # same race in the terminal
python -m pytest
python benchmark.py                                        # repeats the table above
```

Three sample datasets are built in, so you can try it without a file. tkinter comes with Python on Windows and macOS.

| File | Content |
|---|---|
| `automl_studio/app.py` | The window |
| `automl_studio/race.py` | Rounds, corrected t-test, dropping, final score |
| `automl_studio/shapley.py` | The Shapley engine |
| `automl_studio/models.py` | Models and data preparation |
| `automl_studio/storage.py` | Save a model and predict a new file |

## Limits

- Made for tables of up to some ten thousand rows. The models use standard settings and are not tuned.
- Only open model files you made yourself. Like all pickle files, they can run code.

## Status of this code

Rewritten from scratch in 2026. The idea of a live model race in tkinter comes from a prototype I made in 2019.
