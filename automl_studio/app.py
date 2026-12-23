"""The desktop window. Training runs in a worker thread; only the main thread touches the window."""
import ctypes
import queue
import sys
import threading
import time
import tkinter as tk
from pathlib import Path
from tkinter import filedialog, messagebox, ttk

import numpy as np
import pandas as pd
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
from matplotlib.figure import Figure

from . import storage
from .models import BASELINE
from .race import Race
from .samples import SAMPLES
from .shapley import explain

BLUE, GREY, INK, PAPER = "#2a78d6", "#c9c7c0", "#33322e", "#ffffff"
LINES = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300", "#4a3aa7", "#e34948"]


class App(tk.Tk):
    def __init__(self):
        if sys.platform == "win32":  # sharp text on high-resolution screens
            ctypes.windll.shcore.SetProcessDpiAwareness(1)
        super().__init__()
        self.title("AutoML Studio")
        self.scale = self.winfo_fpixels("1i") / 96
        width = min(int(1180 * self.scale), int(self.winfo_screenwidth() * 0.95))
        height = min(int(780 * self.scale), int(self.winfo_screenheight() * 0.88))
        self.geometry(f"{width}x{height}+30+20")
        self.configure(bg=PAPER)
        self.data, self.race, self.importance = None, None, None
        self.events, self.stopping = queue.Queue(), threading.Event()
        self._style()
        self._sidebar()
        self._tabs()
        self.after(100, self._poll)

    # ---------- layout ----------
    def _style(self):
        style = ttk.Style(self)
        style.theme_use("clam")
        style.configure(".", background=PAPER, foreground=INK, font=("Segoe UI", 10))
        style.configure("Title.TLabel", font=("Segoe UI Semibold", 16))
        style.configure("Head.TLabel", font=("Segoe UI Semibold", 11))
        style.configure("Go.TButton", background=BLUE, foreground="white", font=("Segoe UI Semibold", 11), padding=8, borderwidth=0)
        style.map("Go.TButton", background=[("disabled", GREY), ("active", "#1f61b0")])
        style.configure("Horizontal.TProgressbar", background=BLUE)
        style.configure("Treeview", rowheight=int(24 * self.scale), background=PAPER, fieldbackground=PAPER)
        style.configure("Treeview.Heading", font=("Segoe UI Semibold", 10))

    def _sidebar(self):
        side = ttk.Frame(self, padding=18)
        side.pack(side="left", fill="y")
        ttk.Label(side, text="AutoML Studio", style="Title.TLabel").pack(anchor="w")
        ttk.Label(side, text="1. Data", style="Head.TLabel").pack(anchor="w", pady=(14, 4))
        ttk.Button(side, text="Open CSV file", command=self.open_file).pack(fill="x")
        self.sample = ttk.Combobox(side, values=list(SAMPLES), state="readonly", width=26)
        self.sample.set("or choose a sample")
        self.sample.bind("<<ComboboxSelected>>", lambda _: self.set_data(*SAMPLES[self.sample.get()]()))
        self.sample.pack(fill="x", pady=6)
        self.shape = ttk.Label(side, text="No data yet")
        self.shape.pack(anchor="w")
        ttk.Label(side, text="2. Column to predict", style="Head.TLabel").pack(anchor="w", pady=(14, 4))
        self.target = ttk.Combobox(side, state="readonly")
        self.target.pack(fill="x")
        ttk.Label(side, text="3. Race", style="Head.TLabel").pack(anchor="w", pady=(14, 4))
        self.go = ttk.Button(side, text="Start", style="Go.TButton", command=self.start, state="disabled")
        self.go.pack(fill="x")
        self.halt = ttk.Button(side, text="Stop", command=self.stopping.set, state="disabled")
        self.halt.pack(fill="x", pady=6)
        self.bar = ttk.Progressbar(side)
        self.bar.pack(fill="x", pady=(6, 4))
        self.status = ttk.Label(side, text="", wraplength=int(210 * self.scale), justify="left")
        self.status.pack(anchor="w")
        ttk.Label(side, text="4. Use the winner", style="Head.TLabel").pack(anchor="w", pady=(14, 4))
        self.keep = ttk.Button(side, text="Save model", command=self.save_model, state="disabled")
        self.keep.pack(fill="x")
        ttk.Button(side, text="Predict a new file", command=self.predict_file).pack(fill="x", pady=6)

    def _tabs(self):
        self.tabs = ttk.Notebook(self)
        self.tabs.pack(side="right", fill="both", expand=True, padx=(0, 14), pady=14)
        race = ttk.Frame(self.tabs)
        self.tabs.add(race, text="  Live race  ")
        columns = {"model": 210, "score": 90, "spread": 90, "rounds": 80, "status": 200}
        self.board = ttk.Treeview(race, columns=list(columns), show="headings", height=9)
        for name, width in columns.items():
            self.board.heading(name, text=name.capitalize())
            self.board.column(name, width=int(width * self.scale), anchor="w" if name in ("model", "status") else "center")
        self.board.tag_configure("leader", foreground=BLUE, font=("Segoe UI Semibold", 10))
        self.board.tag_configure("dropped", foreground="#8a8880")
        self.board.pack(side="bottom", fill="x", padx=8, pady=8)  # placed first, so the chart gives way to it
        self.race_figure, self.race_canvas = self._figure(race)
        why = ttk.Frame(self.tabs)
        self.tabs.add(why, text="  Why? (Shapley values)  ")
        self.why_figure, self.why_canvas = self._figure(why)

    def _figure(self, parent):
        figure = Figure(figsize=(5, 2), dpi=80 * self.scale, layout="constrained", facecolor=PAPER)
        canvas = FigureCanvasTkAgg(figure, parent)
        canvas.get_tk_widget().pack(fill="both", expand=True, padx=8, pady=8)
        return figure, canvas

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
        self.shape.config(text=f"{len(data):,} rows, {data.shape[1]} columns")
        self.target.config(values=list(data.columns))
        self.target.set(target or data.columns[-1])
        self.go.config(state="normal")

    def start(self):
        try:
            self.race = Race(self.data, self.target.get())
        except ValueError as error:
            messagebox.showwarning("This column cannot be used", str(error))
            return
        self.stopping.clear()
        self.importance = None
        self.go.config(state="disabled")
        self.keep.config(state="disabled")
        self.halt.config(state="normal")
        self.bar.config(maximum=self.race.rounds, value=0)
        self.tabs.select(0)
        self.status.config(text="Starting ...")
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
                self.bar.config(value=number)
                self.status.config(text=f"Round {number} of {self.race.rounds}. About {left:.0f} s left.")
                self._show_table(table)
                self._draw_race(scores)
            elif kind == "explaining":
                self._show_table(rest[0])
                self.status.config(text="Explaining the winner ...")
            else:
                self.go.config(state="normal")
                self.halt.config(state="disabled")
                if kind == "error":
                    messagebox.showerror("The race failed", rest[0])
                elif kind == "stopped":
                    self.status.config(text="Stopped before every model had run once.")
                else:
                    self._draw_why(*rest[0])
                    self.keep.config(state="normal")
                    race = self.race
                    self.bar.config(value=self.race.rounds)
                    self.status.config(text=f"Winner: {race.winner_name}\nTest {race.metric_name}: {race.test_score:.3f}\n"
                                            f"Baseline: {race.baseline_score:.3f}\n{race.fits} model fits in {race.seconds:.0f} s")
        self.after(100, self._poll)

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
        self.board.delete(*self.board.get_children())
        for row in table.itertuples():
            tag = "leader" if row.status == "leader" else "dropped" if row.status.startswith(("dropped", "ref")) else ""
            self.board.insert("", "end", values=(row.model, f"{row.score:.3f}", f"±{row.spread:.3f}", row.rounds, row.status), tags=(tag,))

    def _draw_race(self, scores: dict):
        self.race_figure.clear()
        ax = self.race_figure.add_subplot()
        ends = []
        for colour, (name, values) in zip(LINES, ((n, v) for n, v in scores.items() if n != BASELINE)):
            if values:
                mean = np.cumsum(values) / np.arange(1, len(values) + 1)
                out = name in self.race.dropped
                ax.plot(range(1, len(mean) + 1), mean, color=colour, lw=2, alpha=0.45 if out else 1, label=name)
                ax.plot(len(mean), mean[-1], marker="X" if out else "o", color=colour, ms=8 if out else 6)
                ends.append(mean[-1])
        ax.set_xlim(0.8, self.race.rounds + 0.4)
        ax.set_xticks(range(0, self.race.rounds + 1, 5)[1:])
        ax.set_xlabel("Round (✕ = dropped: clearly worse than the leader)")
        ax.set_ylabel(f"Mean {self.race.metric_name} so far")
        ax.grid(axis="y", color="#eceae4")
        ax.spines[["top", "right"]].set_visible(False)
        ax.legend(loc="center left", bbox_to_anchor=(1.01, 0.5), frameon=False)
        self.race_canvas.draw_idle()

    def _draw_why(self, importance, values, sample, meaning):
        self.importance = importance
        self.why_figure.clear()
        ax = self.why_figure.add_subplot()
        top = importance.head(12).iloc[::-1]
        ax.barh(top.index, top, color=BLUE, height=0.65)
        ax.set_title(f"{self.race.winner_name}: what moves the {meaning}?", loc="left", fontweight="bold", x=-0.25)
        ax.set_xlabel(f"Mean |Shapley value| on {len(sample)} unseen rows")
        ax.spines[["top", "right"]].set_visible(False)
        ax.tick_params(length=0)
        self.why_canvas.draw_idle()
