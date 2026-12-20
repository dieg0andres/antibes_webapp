"""Render the MyTodoist sunrise and check mark with .venv/bin/python tools/build_mytodoist_icons.py."""

from math import cos, pi
from pathlib import Path

from PIL import Image, ImageDraw, ImageFilter


OUTPUT = Path(__file__).resolve().parents[1] / "mytodoist/static/mytodoist/icons"
SIZE = 2048


def render(scale=1.0):
    # Opaque, full-bleed coastline. The OS supplies its own corner mask.
    sky = Image.new("RGB", (SIZE, SIZE), "#103368")
    water = Image.new("RGB", sky.size, "#13add0")
    image = Image.composite(water, sky, Image.linear_gradient("L").resize(sky.size))
    draw = ImageDraw.Draw(image)
    for level, height, peak, color in (
        (0.62, 0.09, 0.23, "#2cc9c5"),
        (0.72, 0.08, 0.90, "#077bb3"),
        (0.87, 0.09, 0.66, "#124c8b"),
    ):
        wave = [(x, SIZE * (level - height * cos(1.65 * pi * (x / SIZE - peak)))) for x in range(SIZE)]
        draw.polygon([*wave, (SIZE, SIZE), (0, SIZE)], fill=color)

    def point(x, y):
        return tuple(round(SIZE * (0.5 + scale * (v - 0.5))) for v in (x, y))

    draw.circle(point(0.31, 0.28), SIZE * scale * 0.108, fill="#ffc04d")
    mark = Image.new("L", image.size)
    pen = ImageDraw.Draw(mark)
    points = [point(0.205, 0.515), point(0.41, 0.71), point(0.795, 0.295)]
    radius = round(SIZE * scale * 0.063)
    pen.line(points, fill=255, width=radius * 2)
    for center in points:
        pen.circle(center, radius, fill=255)
    shadow = mark.filter(ImageFilter.GaussianBlur(SIZE / 48))
    image.paste("#0a547e", (0, SIZE // 48, SIZE, SIZE + SIZE // 48), shadow)
    image.paste("white", (0, 0, SIZE, SIZE), mark)
    return image


if __name__ == "__main__":
    OUTPUT.mkdir(parents=True, exist_ok=True)
    icon = render()
    for size, name in [(180, "apple-touch-icon"), (192, "icon-192"), (512, "icon-512")]:
        icon.resize((size, size), Image.Resampling.LANCZOS).save(OUTPUT / f"{name}.png", optimize=True)
    # Keep the sun and the full check inside the central 80% safe circle.
    render(0.87).resize((512, 512), Image.Resampling.LANCZOS).save(OUTPUT / "maskable-512.png", optimize=True)
