"""Drive the real window on a sample dataset and save the pictures used in the README (Windows)."""
from PIL import ImageGrab

from automl_studio.app import App
from automl_studio.samples import breast_cancer


def grab(app: App, path: str) -> None:
    app.update()
    x, y = app.winfo_rootx(), app.winfo_rooty()
    ImageGrab.grab((x, y, x + app.winfo_width(), y + app.winfo_height())).save(path)


def main() -> None:
    app = App()
    app.attributes("-topmost", True)
    app.sample.set("Breast cancer (classes)")
    app.set_data(*breast_cancer())
    app.after(500, app.start)

    def watch():
        if app.importance is None:
            app.after(300, watch)
            return
        app.after(800, finish)

    def finish():
        app.tabs.select(0)
        app.after(500, lambda: (grab(app, "assets/live_race.png"), app.tabs.select(1), app.after(900, last)))

    def last():
        grab(app, "assets/shapley.png")
        app.destroy()

    app.after(1500, watch)
    app.after(100_000, app.destroy)
    app.mainloop()


if __name__ == "__main__":
    main()
