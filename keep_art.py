"""Put only the model's colors on the original page, so the drawing stays as it was.

    python keep_art.py --pages FOLDER --colored FOLDER [--output FOLDER]

The original page supplies the drawing structure and screentones. The colored picture
supplies the colors after its thin lines are reduced. Grayscale intensities are
normalized before the original drawing is applied. Masked lettering is copied
from the original. White stays colorable and black stays black.
"""
import argparse
import sys
from pathlib import Path

import numpy as np
from PIL import Image
from scipy import ndimage

PICTURES = (".jpg", ".jpeg", ".png", ".webp")
BLACK, WHITE = 8, 245  # scanned ink and paper are never exactly 0 and 255
LINE_WIDTH = 7         # dark strokes thinner than this are removed from the colors


def keep_art(page, colored, bubbles=None):
    """Return the original page, at its own size, tinted with the colors of "colored".

    bubbles is a True/False array of the page's size: those pixels stay exactly as scanned.
    """
    page = page.convert("RGB")
    gray = np.asarray(page.convert("L"), dtype=np.float32)
    ink = np.clip((gray - BLACK) / (WHITE - BLACK), 0, 1)

    layer = np.array(colored.convert("RGB").resize(page.size, Image.LANCZOS).convert("YCbCr"))
    layer[..., 0] = ndimage.grey_closing(layer[..., 0], size=LINE_WIDTH)  # the model's own lines go
    # Read colors from paper a little way inside the ink, or black areas leave soft dark edges.
    inside = ndimage.binary_erosion(ink > 0.6, iterations=3).astype(np.float32)
    weight = ndimage.gaussian_filter(inside, 2.0)
    for channel in range(3):
        values = layer[..., channel].astype(np.float32)
        spread = ndimage.gaussian_filter(values * inside, 2.0) / np.maximum(weight, 1e-6)
        smooth = np.where(weight > 0.02, spread, ndimage.gaussian_filter(values, 1.5))
        layer[..., channel] = np.clip(np.rint(smooth), 0, 255)
    colors = np.asarray(Image.fromarray(layer, "YCbCr").convert("RGB"), dtype=np.float32)

    result = np.rint(colors * ink[..., None]).astype(np.uint8)
    original = np.asarray(page)
    keep = margin_lettering(ink)
    if bubbles is not None:
        keep |= bubbles
    result[keep] = original[keep]
    return Image.fromarray(result)


def margin_lettering(ink):
    """Page numbers and other small white things printed on the black margin."""
    height, width = ink.shape
    labels, _ = ndimage.label(ink > 0.2)
    # Only inspect continuous black bands attached to a page edge. Artwork
    # near an edge can contain screentone dots that resemble white letters.
    dark = ink < 0.2
    dark_rows = dark.mean(axis=1) > 0.65
    dark_columns = dark.mean(axis=0) > 0.65

    def edge_band(flags, limit):
        count = 0
        for flag in flags[:limit]:
            if not flag:
                break
            count += 1
        return count

    top = edge_band(dark_rows, round(height * 0.095))
    bottom = edge_band(dark_rows[::-1], round(height * 0.085))
    left = edge_band(dark_columns, round(width * 0.075))
    right = edge_band(dark_columns[::-1], round(width * 0.075))
    keep = np.zeros(ink.shape, dtype=bool)
    for number, (rows, columns) in enumerate(ndimage.find_objects(labels), 1):
        small = (rows.stop - rows.start) < 0.06 * height and (columns.stop - columns.start) < 0.2 * width
        on_black_margin = (rows.stop <= top or rows.start >= height - bottom
                           or columns.stop <= left or columns.start >= width - right)
        if small and on_black_margin:
            box = (slice(max(rows.start - 2, 0), rows.stop + 2), slice(max(columns.start - 2, 0), columns.stop + 2))
            keep[box] |= ndimage.binary_dilation(labels[box] == number, iterations=2)
    return keep


def main():
    parser = argparse.ArgumentParser(description="Keep the original art under the model's colors.")
    parser.add_argument("--pages", type=Path, required=True, help="the black and white pages")
    parser.add_argument("--colored", type=Path, required=True, help="the colored pages")
    parser.add_argument("--output", type=Path, help="where to save (default: <colored>\\art_kept)")
    args = parser.parse_args()

    output = args.output or args.colored / "art_kept"
    if output.resolve() in (args.pages.resolve(), args.colored.resolve()):
        sys.exit("the output folder must be a different folder")
    pages = {p.stem: p for p in args.pages.iterdir() if p.suffix.lower() in PICTURES}
    found = sorted(p for p in args.colored.iterdir() if p.suffix.lower() in PICTURES and p.stem in pages)
    if not found:
        sys.exit("no colored pages in %s match the pages in %s" % (args.colored, args.pages))
    output.mkdir(parents=True, exist_ok=True)
    for number, path in enumerate(found, 1):
        page = Image.open(pages[path.stem])
        mask = args.colored / "masks" / (path.stem + ".png")
        if not mask.exists():  # the colorizer's raw folder sits beside its masks folder
            mask = args.colored.parent / "masks" / (path.stem + ".png")
        bubbles = None
        if mask.exists():
            bubbles = np.asarray(Image.open(mask).convert("L").resize(page.size)) > 127
        keep_art(page, Image.open(path), bubbles).save(output / (path.stem + ".png"))
        print("%d/%d %s" % (number, len(found), path.name), flush=True)
    print("saved to", output)


if __name__ == "__main__":
    main()
