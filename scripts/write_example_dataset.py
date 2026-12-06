"""Draw a tiny example dataset so the caption layout is visible on disk."""

from pathlib import Path

from PIL import Image, ImageDraw

ROOT = Path(__file__).resolve().parents[1] / "data" / "example-dataset"

IMAGES = [
    ("bowl.png", (176, 78, 52), "a flat study of a round ember-colored bowl on a warm gray field"),
    ("cup.png", (140, 64, 46), "a flat study of a handleless ember cup, centered, with a soft shadow"),
    ("plate.png", (196, 112, 72), "a flat study of a shallow ember plate seen from above"),
    ("pitcher.png", (120, 52, 40), "a flat study of a small ember pitcher in three-quarter view"),
]


def main() -> None:
    ROOT.mkdir(parents=True, exist_ok=True)
    for name, color, caption in IMAGES:
        image = Image.new("RGB", (160, 160), (232, 224, 214))
        draw = ImageDraw.Draw(image)
        draw.ellipse((38, 48, 122, 118), fill=color)
        draw.ellipse((58, 62, 96, 88), fill=(244, 236, 226))
        image.save(ROOT / name)
        (ROOT / Path(name).with_suffix(".txt").name).write_text(caption + "\n", encoding="utf-8")
    print(f"Wrote {len(IMAGES)} examples to {ROOT}")


if __name__ == "__main__":
    main()
