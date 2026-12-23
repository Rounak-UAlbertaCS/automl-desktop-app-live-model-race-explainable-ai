"""Drive the real window on a sample dataset and record the pictures and the demo used in the README (Windows)."""
from PIL import Image, ImageGrab

from automl_studio.app import RACE, WHY, App
from automl_studio.samples import breast_cancer

FRAMES = []


def grab(app: App) -> Image.Image:
    app.update_idletasks()
    x, y = app.winfo_rootx(), app.winfo_rooty()
    return ImageGrab.grab((x + 6, y, x + app.winfo_width() - 6, y + app.winfo_height() - 10))


def small(picture: Image.Image) -> Image.Image:
    return picture.resize((960, round(picture.height * 960 / picture.width)), Image.LANCZOS)


def save_demo(path: str) -> None:
    # one shared palette keeps the colours steady; the first and last views stay longer
    palette = FRAMES[-2].quantize(128)
    frames = [f.quantize(palette=palette, dither=Image.Dither.NONE) for f in FRAMES]
    times = [1200] + [350] * (len(frames) - 3) + [2500, 4000]
    frames[0].save(path, save_all=True, append_images=frames[1:], duration=times, loop=0, optimize=True)


def main() -> None:
    app = App()
    app.attributes("-topmost", True)
    app.sample.set("Breast cancer (classes)")
    app.set_data(*breast_cancer())

    def begin():
        FRAMES.append(small(grab(app)))
        app.start()
        app.after(400, watch)

    def watch():
        if app.importance is None:
            FRAMES.append(small(grab(app)))
            app.after(450, watch)
        else:
            app.after(700, finish)

    def finish():
        app.show(RACE)
        app.after(500, show_race)

    def show_race():
        picture = grab(app)
        picture.save("assets/live_race.png")
        FRAMES.append(small(picture))
        app.show(WHY)
        app.after(900, show_shapley)

    def show_shapley():
        picture = grab(app)
        picture.save("assets/shapley.png")
        FRAMES.append(small(picture))
        save_demo("assets/demo.gif")
        app.destroy()

    app.after(1500, begin)
    app.after(100_000, app.destroy)
    app.mainloop()


if __name__ == "__main__":
    main()
