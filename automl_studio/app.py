"""The desktop window. Training runs in a worker thread; only the main thread touches the window."""
import queue
import threading
import time
from pathlib import Path
from tkinter import filedialog, messagebox

import customtkinter as ctk
import numpy as np
import pandas as pd
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
from matplotlib.figure import Figure

from . import storage
from .models import BASELINE
from .race import Race
from .samples import SAMPLES
from .shapley import explain

BACK, CARD, EDGE = "#0f1521", "#182131", "#263247"
TEXT, SOFT, FAINT = "#eef2f8", "#9fb0c8", "#7587a3"
ACCENT, ACCENT_DARK = "#2dd4bf", "#1fa896"
FONT = "Segoe UI"
RACE, WHY = "Live race", "Why this winner?"


def spread(heights: list[float], gap: float) -> np.ndarray:
    """Move label heights apart until neighbours are at least `gap` away, staying close to the lines."""
    order = np.argsort(heights, kind="stable")
    y = np.array(heights, dtype=float)[order]
    for _ in range(500):
        short = gap - np.diff(y)
        if not (short > gap * 1e-3).any():
            break
        push = np.clip(short, 0, None) / 2
        y[:-1] -= push
        y[1:] += push
    out = np.empty_like(y)
    out[order] = y
    return out


class App(ctk.CTk):
    def __init__(self):
        ctk.set_appearance_mode("dark")
        super().__init__(fg_color=BACK)
        self.title("AutoML Studio")
        self.geometry("1240x740+30+20")
        self.minsize(1080, 660)
        self.data, self.race, self.importance = None, None, None
        self.events, self.stopping = queue.Queue(), threading.Event()
        self.grid_columnconfigure(1, weight=1)
        self.grid_rowconfigure(0, weight=1)
        self._sidebar()
        self._main()
        self.after(100, self._poll)

    # ---------- layout ----------
    def _text(self, parent, text="", size=13, colour=SOFT, bold=False, **options):
        return ctk.CTkLabel(parent, text=text, text_color=colour, font=(FONT, size, "bold" if bold else "normal"), **options)

    def _button(self, parent, text, command, **options):
        style = {"fg_color": EDGE, "hover_color": "#33425c", "text_color": TEXT, "height": 36, "corner_radius": 8, "font": (FONT, 13)}
        return ctk.CTkButton(parent, text=text, command=command, **(style | options))

    def _menu(self, parent, values, command=None):
        return ctk.CTkOptionMenu(parent, values=values, command=command, height=36, corner_radius=8, fg_color=EDGE, button_color=EDGE,
                                 button_hover_color="#33425c", text_color=TEXT, dropdown_fg_color=CARD, dropdown_text_color=TEXT,
                                 font=(FONT, 13), dropdown_font=(FONT, 12), dynamic_resizing=False)

    def _sidebar(self):
        side = ctk.CTkFrame(self, width=236, fg_color=CARD, corner_radius=0)
        side.grid(row=0, column=0, sticky="ns")
        side.pack_propagate(False)

        def place(widget, top=0, bottom=8):
            widget.pack(fill="x", padx=20, pady=(top, bottom))
            return widget
        place(self._text(side, "AutoML Studio", 20, TEXT, True, anchor="w"), 22, 18)
        place(self._text(side, "DATA", 11, FAINT, True, anchor="w"), 0, 4)
        place(self._button(side, "Open CSV file", self.open_file))
        self.sample = place(self._menu(side, list(SAMPLES), lambda name: self.set_data(*SAMPLES[name]())))
        self.sample.set("Try a sample")
        self.shape = place(self._text(side, "No data yet", 12, anchor="w"), 0, 14)
        place(self._text(side, "COLUMN TO PREDICT", 11, FAINT, True, anchor="w"), 0, 4)
        self.target = place(self._menu(side, [""]), 0, 22)
        self.target.set("")
        self.go = place(self._button(side, "Start race", self.start, fg_color=ACCENT, hover_color=ACCENT_DARK, text_color=BACK, height=42,
                                     text_color_disabled="#0f3b3a", font=(FONT, 15, "bold"), state="disabled"))
        self.halt = place(self._button(side, "Stop", self.stopping.set, state="disabled"))
        self.bar = place(ctk.CTkProgressBar(side, height=6, fg_color=EDGE, progress_color=ACCENT), 6, 6)
        self.bar.set(0)
        self.status = place(self._text(side, "", 12, anchor="w", justify="left", wraplength=196))
        self.predict = self._button(side, "Predict a new file", self.predict_file)
        self.predict.pack(side="bottom", fill="x", padx=20, pady=(0, 22))
        self.keep = self._button(side, "Save model", self.save_model, state="disabled")
        self.keep.pack(side="bottom", fill="x", padx=20, pady=(0, 8))

    def _main(self):
        main = ctk.CTkFrame(self, fg_color=BACK)
        main.grid(row=0, column=1, sticky="nsew", padx=20, pady=20)
        main.grid_rowconfigure(2, weight=1)
        main.grid_columnconfigure(0, weight=1)

        cards = ctk.CTkFrame(main, fg_color=BACK)
        cards.grid(row=0, column=0, columnspan=2, sticky="ew")
        self.cards = {}
        for column, name in enumerate(("Leader", "Test score", "Baseline", "Work saved")):
            cards.grid_columnconfigure(column, weight=2 if column == 0 else 1, uniform="card")
            card = ctk.CTkFrame(cards, fg_color=CARD, corner_radius=12)
            card.grid(row=0, column=column, sticky="ew", padx=(0 if column == 0 else 12, 0))
            title = self._text(card, name, 12, anchor="w")
            title.pack(fill="x", padx=16, pady=(10, 0))
            value = self._text(card, "–", 21, ACCENT if column == 0 else TEXT, True, anchor="w")
            value.pack(fill="x", padx=16, pady=(0, 10))
            self.cards[name] = (title, value)

        self.view = ctk.CTkSegmentedButton(main, values=[RACE, WHY], command=self.show, height=32, corner_radius=8, fg_color=CARD,
                                           selected_color=EDGE, selected_hover_color=EDGE, unselected_color=CARD,
                                           unselected_hover_color=EDGE, text_color=TEXT, font=(FONT, 13))
        self.view.grid(row=1, column=0, sticky="w", pady=14)
        self.pages = {}
        for name in (RACE, WHY):
            page = ctk.CTkFrame(main, fg_color=CARD, corner_radius=12)
            figure = Figure(figsize=(5, 3), dpi=80 * ctk.ScalingTracker.get_window_scaling(self), layout="constrained", facecolor=CARD)
            figure.get_layout_engine().set(w_pad=0.1, h_pad=0.1)
            canvas = FigureCanvasTkAgg(figure, page)
            canvas.get_tk_widget().configure(bg=CARD, highlightthickness=0)
            canvas.get_tk_widget().pack(fill="both", expand=True, padx=14, pady=14)
            self.pages[name] = (page, figure, canvas)

        self.board = ctk.CTkFrame(main, fg_color=CARD, corner_radius=12, width=270)
        self.board.grid_propagate(False)
        self.board.grid_columnconfigure(0, weight=1)
        self._text(self.board, "Ranking", 14, TEXT, True, anchor="w").grid(row=0, column=0, sticky="w", padx=16, pady=(14, 6))
        self.rows = []
        for i in range(8):
            name = self._text(self.board, "", 13, anchor="w")
            name.grid(row=2 * i + 1, column=0, sticky="w", padx=(16, 4), pady=(5, 0))
            score = self._text(self.board, "", 13, anchor="e")
            score.grid(row=2 * i + 1, column=1, sticky="e", padx=(0, 16), pady=(5, 0))
            note = self._text(self.board, "", 11, FAINT, anchor="w", height=14)
            note.grid(row=2 * i + 2, column=0, columnspan=2, sticky="w", padx=16)
            self.rows.append((name, score, note))
        self.show(RACE)

    def show(self, name: str):
        """Switch between the race and the explanation."""
        self.view.set(name)
        for other, (page, _, _) in self.pages.items():
            if other != name:
                page.grid_forget()
        self.pages[name][0].grid(row=2, column=0, columnspan=1 if name == RACE else 2, sticky="nsew")
        if name == RACE:
            self.board.grid(row=2, column=1, sticky="ns", padx=(14, 0))
        else:
            self.board.grid_forget()

    def _card(self, name: str, value: str, title: str | None = None):
        self.cards[name][0].configure(text=title or name)
        self.cards[name][1].configure(text=value)

    # ---------- actions ----------
    def open_file(self):
        path = filedialog.askopenfilename(filetypes=[("CSV files", "*.csv")])
        if path:
            try:
                self.set_data(pd.read_csv(path))
            except Exception as error:
                messagebox.showerror("Cannot read this file", str(error))

    def set_data(self, data: pd.DataFrame, target: str | None = None):
        self.data = data
        self.shape.configure(text=f"{len(data):,} rows, {data.shape[1]} columns")
        self.target.configure(values=[str(c) for c in data.columns])
        self.target.set(target or str(data.columns[-1]))
        self.go.configure(state="normal")

    def start(self):
        try:
            self.race = Race(self.data, self.target.get())
        except ValueError as error:
            messagebox.showwarning("This column cannot be used", str(error))
            return
        self.stopping.clear()
        self.importance = None
        self.go.configure(state="disabled")
        self.keep.configure(state="disabled")
        self.halt.configure(state="normal")
        self.bar.set(0)
        for name in self.cards:
            self._card(name, "–")
        self.show(RACE)
        self.status.configure(text="Starting ...")
        threading.Thread(target=self._work, args=(self.race,), daemon=True).start()

    def _work(self, race: Race):
        try:
            started = time.perf_counter()
            for number in race.run(self.stopping.is_set):
                left = (time.perf_counter() - started) / number * (race.rounds - number)
                # copies: the window must not read lists that this thread is changing
                self.events.put(("round", number, left, race.table(), {k: list(v) for k, v in race.scores.items()}))
            if not all(race.scores[n] for n in race.models):
                self.events.put(("stopped",))
                return
            race.finish()
            self.events.put(("explaining", race.table()))
            self.events.put(("done", explain(race.winner, race.x_train, race.x_test)))
        except Exception as error:
            self.events.put(("error", str(error)))

    def _poll(self):
        while not self.events.empty():
            kind, *rest = self.events.get()
            if kind == "round":
                number, left, table, scores = rest
                self.bar.set(number / self.race.rounds)
                self.status.configure(text=f"Round {number} of {self.race.rounds}\nAbout {left:.0f} s left")
                self._show_table(table)
                self._draw_race(table, scores)
            elif kind == "explaining":
                self._show_table(rest[0])
                self.status.configure(text="Explaining the winner ...")
            else:
                self.go.configure(state="normal")
                self.halt.configure(state="disabled")
                if kind == "error":
                    messagebox.showerror("The race failed", rest[0])
                elif kind == "stopped":
                    self.status.configure(text="Stopped before every model had run once.")
                else:
                    self._draw_why(*rest[0])
                    self._show_result()
        self.after(100, self._poll)

    def _show_result(self):
        race = self.race
        self.keep.configure(state="normal")
        self.bar.set(1)
        self._card("Leader", race.winner_name, "Winner")
        self._card("Test score", f"{race.test_score:.3f}", f"Test {race.metric_name}")
        self._card("Baseline", f"{race.baseline_score:.3f}")
        self._card("Work saved", f"{1 - race.fits / (race.rounds * len(race.models)):.0%}")
        self.status.configure(text=f"Done: {race.fits} model fits\nin {race.seconds:.0f} s")

    def save_model(self):
        path = filedialog.asksaveasfilename(defaultextension=".joblib", filetypes=[("Model", "*.joblib")])
        if path:
            storage.save(self.race, path)

    def predict_file(self):
        model = filedialog.askopenfilename(title="Your saved model", filetypes=[("Model", "*.joblib")])
        table = model and filedialog.askopenfilename(title="File to predict", filetypes=[("CSV files", "*.csv")])
        if not table:
            return
        try:
            out = Path(table).with_name(Path(table).stem + "_predicted.csv")
            storage.predict(storage.load(model), pd.read_csv(table)).to_csv(out, index=False)
            messagebox.showinfo("Done", f"Saved {out.name} next to your file.")
        except Exception as error:
            messagebox.showerror("Cannot predict this file", str(error))

    # ---------- drawing ----------
    def _show_table(self, table: pd.DataFrame):
        table = table[table["model"] != BASELINE]
        for place, ((name, score, note), row) in enumerate(zip(self.rows, table.itertuples()), start=1):
            leads, out = row.status == "leader", row.status.startswith("dropped")
            colour = ACCENT if leads else FAINT if out else TEXT
            name.configure(text=f"{place}  {row.model}", text_color=colour)
            score.configure(text=f"{row.score:.3f}", text_color=colour)
            note.configure(text="    " + row.status)
        self._card("Leader", table[table["status"] == "leader"]["model"].iloc[0], "Leader so far")

    def _axes(self, page: str):
        _, figure, canvas = self.pages[page]
        figure.clear()
        ax = figure.add_subplot(facecolor=CARD)
        ax.spines[:].set_visible(False)
        ax.tick_params(length=0, colors=SOFT)
        return figure, canvas, ax

    def _draw_race(self, table: pd.DataFrame, scores: dict):
        """One bright line for the leader, quiet lines for the rest, and each name beside its own line."""
        figure, canvas, ax = self._axes(RACE)
        status = dict(zip(table["model"], table["status"]))
        ends = []
        for name, values in scores.items():
            if name == BASELINE or not values:
                continue
            mean = np.cumsum(values) / np.arange(1, len(values) + 1)
            leads, out = status[name] == "leader", status[name].startswith("dropped")
            colour = ACCENT if leads else "#41506a" if out else "#7d90ad"
            ax.plot(range(1, len(mean) + 1), mean, color=colour, lw=3 if leads else 1.4, zorder=3 if leads else 2, ls="--" if out else "-")
            ax.plot(len(mean), mean[-1], marker="x" if out else "o", color=colour, ms=7 if leads or out else 4, mew=2, zorder=4)
            ends.append((name, len(mean), mean[-1], leads, out))

        plain = {"facecolor": CARD, "edgecolor": "none", "pad": 1.5}  # hides the grid behind a name
        racing = [e for e in ends if not e[4]]
        lowest, highest = min(min(line.get_ydata()) for line in ax.lines), max(max(line.get_ydata()) for line in ax.lines)
        for _ in range(4):  # the labels need room, which changes the scale, which changes the room
            gap = (highest - lowest) * 18 / (0.8 * figure.get_figheight() * 72)
            heights = spread([e[2] for e in racing], gap)
            lowest, highest = min(lowest, heights.min()), max(highest, heights.max())
        margin = max((highest - lowest) * 0.05, 1e-3)
        ax.set_ylim(lowest - margin, highest + margin)
        for (name, x, y, leads, _), height in zip(racing, heights):
            ax.plot([x + 0.3, x + 1.0], [y, height], color=EDGE, lw=1, zorder=1)
            ax.text(x + 1.2, height, name, va="center", color=ACCENT if leads else SOFT, fontweight="bold" if leads else "normal", bbox=plain)
        for name, x, y, _, out in ends:
            if out:
                ax.annotate(name, (x, y), xytext=(10, 0), textcoords="offset points", va="center", color=FAINT, bbox=plain)

        ax.set_xlim(0.7, self.race.rounds * 1.45)
        ax.set_xticks(range(5, self.race.rounds + 1, 5))
        ax.locator_params(axis="y", nbins=5)
        ax.set_xlabel("Round", color=SOFT)
        ax.set_title(f"Mean {self.race.metric_name} so far", loc="left", color=TEXT, fontweight="bold", fontsize=12, pad=12)
        ax.grid(axis="y", color=EDGE, lw=0.7)
        ax.set_axisbelow(True)
        canvas.draw_idle()

    def _draw_why(self, importance, values, sample, meaning):
        self.importance = importance
        _, canvas, ax = self._axes(WHY)
        top = importance.head(10).iloc[::-1]
        ax.barh(top.index, top, color=["#3d5a78"] * (len(top) - 3) + [ACCENT] * min(3, len(top)), height=0.55)
        for y, value in enumerate(top):
            ax.text(value + top.max() * 0.012, y, f"{value:.3g}", va="center", color=SOFT, fontsize=9)
        ax.set_xticks([])
        ax.tick_params(axis="y", colors=TEXT, pad=8)
        ax.set_title(f"What moves the {meaning}?", loc="left", color=TEXT, fontweight="bold", fontsize=12, pad=12)
        ax.set_xlabel(f"Mean |Shapley value| on {len(sample)} unseen rows. The top three are highlighted.", color=SOFT, loc="left")
        canvas.draw_idle()
