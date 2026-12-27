"""Find the characters in a folder of pages and cut one face close-up for each main one.

    python find_faces.py PAGES_FOLDER OUTPUT_FOLDER     only find and group, nothing is colored

Unfinished: not tested, and auto_color.py does not call it yet.
It uses the files that get_lock_models.py downloads.
"""
import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw
from scipy import ndimage
from scipy.cluster.hierarchy import fcluster, linkage
from scipy.spatial.distance import squareform

sys.path.insert(0, str(Path(__file__).resolve().parent))  # ComfyUI's Python does not do this by itself
import color_lock

IMAGES = (".jpg", ".jpeg", ".png", ".webp")
FACE = ["face", "eyes", "nose", "mouth"]
HEAD = FACE + ["eyewear", "ears", "earwear", "hair", "headwear"]
BODY = ["neck", "neckwear", "topwear"]
MIN_FACE = 0.045  # a face smaller than this part of the page height makes a poor close-up


def _are(labels, names):
    return np.isin(labels, [color_lock.PARTS.index(n) for n in names])


def _square(picture):
    side = max(picture.size)
    canvas = Image.new("RGB", (side, side), "white")
    canvas.paste(picture, ((side - picture.width) // 2, (side - picture.height) // 2))
    return canvas


def heads_on(page, bubbles, models):
    """Every face on the page that is big enough, each cut out with its hair and collar on white."""
    found = []
    for x0, y0, x1, y1 in models.people(page):
        pad = round(0.06 * max(x1 - x0, y1 - y0))
        x0, y0 = max(x0 - pad, 0), max(y0 - pad, 0)
        x1, y1 = min(x1 + pad, page.width), min(y1 + pad, page.height)
        if min(x1 - x0, y1 - y0) < 48:
            continue
        crop = page.crop((x0, y0, x1, y1))
        labels = models.parts(crop)
        regions, count = ndimage.label(ndimage.binary_dilation(_are(labels, FACE), iterations=2))
        if not count:
            continue
        face = regions == np.bincount(regions.ravel())[1:].argmax() + 1
        ys, xs = np.nonzero(face)
        width, height = xs.max() - xs.min() + 1, ys.max() - ys.min() + 1
        if min(width, height) < MIN_FACE * page.height:
            continue
        # the hair that touches this face, not anybody else's
        regions, _ = ndimage.label(_are(labels, HEAD) | face)
        ids = np.unique(regions[face])
        head = np.isin(regions, ids[ids > 0])
        hy, hx = np.nonzero(head)
        # hair can run on a long way, so stay near the face
        left = max(int(hx.min()), int(xs.min() - 0.8 * width), 0)
        right = min(int(hx.max()) + 1, int(xs.max() + 0.8 * width))
        top = max(int(hy.min()), int(ys.min() - 1.0 * height), 0)
        bottom = min(labels.shape[0], int(ys.max() + 0.55 * height))
        # anything that is not this person's head or collar (hands, things held, lettering) turns white
        keep = ndimage.binary_dilation(head | _are(labels, BODY), iterations=4)
        keep &= ~bubbles[y0:y1, x0:x1]
        clean = np.array(crop)
        clean[~keep] = 255
        cut = Image.fromarray(clean[top:bottom, left:right])
        box = (x0 + left, y0 + top, x0 + right, y0 + bottom)
        area = (x0 + int(xs.min()), y0 + int(ys.min()), x0 + int(xs.max()), y0 + int(ys.max()))
        margin = round(0.07 * max(cut.size))
        framed = Image.new("RGB", (cut.width + 2 * margin, cut.height + 2 * margin), "white")
        framed.paste(cut, (margin, margin))
        edge = box[0] <= 4 or box[1] <= 4 or box[2] >= page.width - 4 or box[3] >= page.height - 4
        found.append({"picture": framed, "box": box, "face": area, "size": float(min(width, height)), "edge": edge})
    # two person boxes can land on the same face
    found.sort(key=lambda h: -h["size"])
    unique = []
    for head in found:
        if all(color_lock._iou(head["face"], other["face"]) < 0.35 for other in unique):
            unique.append(head)
    return unique


def group(heads, models, threshold):
    """Which heads are the same character. Returns the groups, most important first."""
    if len(heads) < 2:
        return [list(range(len(heads)))] if heads else [], np.zeros((len(heads), len(heads)))
    prints = np.stack([models.features(_square(h["picture"])) for h in heads]).astype(np.float32)
    difference = np.array(models.metric.run(["output"], {"input": prints})[0], np.float64)
    difference = np.clip((difference + difference.T) / 2, 0, None)
    np.fill_diagonal(difference, 0)
    ids = fcluster(linkage(squareform(difference, checks=False), "average"), t=threshold, criterion="distance")
    groups = [list(np.nonzero(ids == i)[0]) for i in np.unique(ids)]
    groups.sort(key=lambda g: -sum(heads[i]["size"] for i in g))
    return groups, difference


def best_of(members, heads, difference):
    """The clearest head of a group: big, typical of the group, and not cut off by the page edge."""
    def score(i):
        typical = 1 - float(difference[i, members].mean()) if len(members) > 1 else 1
        return heads[i]["size"] * typical ** 2 * (0.6 if heads[i]["edge"] else 1)
    return max(members, key=score)


def overview(heads, groups, chosen, target):
    """A picture of what was found: one row per group, the picked close-up framed in red."""
    side, columns = 150, 9
    rows = [(g, members[k:k + columns]) for g, members in enumerate(groups)
            for k in range(0, len(members), columns)]
    sheet = Image.new("RGB", (90 + side * columns, side * max(len(rows), 1)), (200, 200, 200))
    draw = ImageDraw.Draw(sheet)
    for row, (g, members) in enumerate(rows):
        draw.text((6, row * side + 6), "group %d%s" % (g + 1, "\nused" if g in chosen else ""), fill="black")
        for column, i in enumerate(members):
            small = _square(heads[i]["picture"]).resize((side - 6, side - 6), Image.LANCZOS)
            x, y = 90 + column * side, row * side
            if chosen.get(g) == i:
                draw.rectangle((x, y, x + side - 1, y + side - 1), fill=(220, 0, 0))
            sheet.paste(small, (x + 3, y + 3))
            draw.text((x + 6, y + 6), heads[i]["page"], fill=(220, 0, 0))
    sheet.save(target)


def find_cast(pages, mask_for, most=4, threshold=None, sheet=None):
    """One close-up (a PIL picture, still black and white) for each main character, most important first.

    mask_for(path, page) gives the page's speech bubble mask. Only characters seen twice or more count:
    colors can only drift for someone who comes back.
    """
    missing = color_lock.missing_files()
    if missing:
        sys.exit("finding faces needs the files from get_lock_models.py:\n  " + "\n  ".join(missing))
    models = color_lock.Models()
    threshold = threshold or models.threshold
    heads = []
    for number, path in enumerate(pages, 1):
        page = Image.open(path).convert("RGB")
        new = heads_on(page, mask_for(path, page), models)
        for head in new:
            head["page"] = path.stem
        heads += new
        print("finding faces: %d/%d %s, %d found" % (number, len(pages), path.name, len(new)), flush=True)
    groups, difference = group(heads, models, threshold)
    chosen = {g: best_of(members, heads, difference)
              for g, members in enumerate(groups[:most]) if len(members) > 1}
    if sheet:
        overview(heads, groups, chosen, sheet)
    cast = [heads[i] for i in chosen.values()]
    del models  # give the graphics memory back before coloring
    import torch
    torch.cuda.empty_cache()
    return cast


def main():
    import argparse
    import auto_color
    parser = argparse.ArgumentParser(description="Find and group the faces in a folder of pages.")
    parser.add_argument("pages", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--most", type=int, default=4)
    parser.add_argument("--threshold", type=float)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    pages = sorted(p for p in args.pages.iterdir() if p.suffix.lower() in IMAGES)
    color_lock.free_comfy(auto_color.SERVER)
    cast = find_cast(pages, lambda path, page: auto_color.detect_bubbles(page, rim=0), args.most,
                     args.threshold, args.output / "faces_picked.png")
    for letter, head in zip("abcdefghijklmnopqrstuvwxyz", cast):
        head["picture"].save(args.output / ("person_%s.png" % letter))
        print("person_%s from page %s at %s" % (letter, head["page"], head["box"]))


if __name__ == "__main__":
    main()
