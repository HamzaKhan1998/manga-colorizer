"""Color lock: repaint each character's hair and clothes to the same colors on every colored page.

It runs after coloring. Turn it on with "color_lock = yes" in config.ini, or run it by itself:

    python color_lock.py                      lock the pages in output_folder
    python color_lock.py --colored FOLDER     lock some other folder of colored pages

Results go to <colored folder>\\locked, with report.txt saying what was changed. The colored pages
themselves are never modified. It needs the files that get_lock_models.py downloads.

A character's colors come from, in this order:
  1. the story description, when a sentence names them and gives a color
  2. their close-up pictures in the characters folder
  3. the color they have on most pages (for parts the close-up does not show)
"""
import argparse, configparser, json, re, sys, time, urllib.request
from pathlib import Path

import numpy as np
from PIL import Image
from scipy import ndimage

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))  # ComfyUI's Python does not add the script's folder by itself
import story

MODELS = HERE / "lock_models"
LIBS = HERE / "lock_libs"
SHIM = HERE / "lock_shim"
CODE = MODELS / "seethrough_code"
PERSON_MODEL = MODELS / "person_detect.onnx"
CCIP_FEATURES = MODELS / "ccip_model_feat.onnx"
CCIP_METRIC = MODELS / "ccip_model_metrics.onnx"
CCIP_SETTINGS = MODELS / "ccip_metrics.json"
PARTS_MODEL = MODELS / "l2d_sam_iter2.pt"
IMAGES = (".jpg", ".jpeg", ".png", ".webp")

# the labels of the segmentation model, in its order
PARTS = ["hair", "headwear", "face", "eyes", "eyewear", "ears", "earwear", "nose", "mouth", "neck", "neckwear",
         "topwear", "handwear", "bottomwear", "legwear", "footwear", "tail", "wings", "objects"]
DEFAULT_PARTS = "hair, headwear, neckwear, topwear, bottomwear, footwear, eyes"


# ---------------------------------------------------------------- color math

_TO_XYZ = np.array([[0.4124, 0.3576, 0.1805], [0.2126, 0.7152, 0.0722], [0.0193, 0.1192, 0.9505]], np.float32)
_FROM_XYZ = np.linalg.inv(_TO_XYZ).astype(np.float32)
_WHITE = _TO_XYZ.sum(axis=1)


def rgb_to_lab(rgb):
    """uint8 RGB (..., 3) to CIE Lab: L is brightness 0-100, a and b are the color."""
    c = np.asarray(rgb, np.float32) / 255
    c = np.where(c > 0.04045, ((c + 0.055) / 1.055) ** 2.4, c / 12.92)
    xyz = (c @ _TO_XYZ.T) / _WHITE
    f = np.where(xyz > 0.008856, np.cbrt(xyz), 7.787 * xyz + 16 / 116)
    return np.stack([116 * f[..., 1] - 16, 500 * (f[..., 0] - f[..., 1]), 200 * (f[..., 1] - f[..., 2])],
                    axis=-1).astype(np.float32)


def lab_to_rgb(lab):
    y = (lab[..., 0] + 16) / 116
    f = np.stack([y + lab[..., 1] / 500, y, y - lab[..., 2] / 200], axis=-1)
    xyz = np.where(f > 0.206893, f ** 3, (f - 16 / 116) / 7.787) * _WHITE
    c = np.clip(xyz @ _FROM_XYZ.T, 0, 1)
    c = np.where(c > 0.0031308, 1.055 * c ** (1 / 2.4) - 0.055, 12.92 * c)
    return np.clip(np.rint(c * 255), 0, 255).astype(np.uint8)


def same_color(lab, center, radius=22):
    """Which pixels belong to this color. Brightness counts half, so shading stays with its cloth."""
    difference = lab - center
    return np.sqrt((difference[..., 0] * 0.5) ** 2 + difference[..., 1] ** 2 + difference[..., 2] ** 2) < radius


def main_color(pixels, eyes=False, least=60):
    """The most common color among these Lab pixels (N, 3), leaving out black lines and white glints."""
    keep = (pixels[:, 0] > 6) & (pixels[:, 0] < 97)
    if eyes:  # the whites of the eyes are not the eye color
        keep &= np.hypot(pixels[:, 1], pixels[:, 2]) > 12
        least = 15
    pixels = pixels[keep]
    if len(pixels) < least:
        return None
    bins = np.floor(pixels / (20, 10, 10)).astype(np.int32)
    _, index, counts = np.unique(bins, axis=0, return_inverse=True, return_counts=True)
    peak = np.median(pixels[index.reshape(-1) == counts.argmax()], axis=0)
    return np.median(pixels[same_color(pixels, peak)], axis=0)


def repaint(lab, mask, source, target, brightness):
    """Move the pixels of color "source" inside mask to "target", keeping their shading. Edits lab.

    brightness is how much of the difference in lightness to apply (0 keeps the page's lighting).
    Returns the number of pixels changed.
    """
    pick = mask & same_color(lab, source) & (lab[..., 0] > 6)
    if not pick.any():
        return 0
    soft = ndimage.gaussian_filter(pick.astype(np.float32), 0.7)
    soft = np.where(mask & (lab[..., 0] > 6), soft, 0)[..., None]
    shift = (target - source) * np.array([brightness, 1, 1], np.float32)
    lab += soft * shift
    np.clip(lab[..., 0], 0, 100, out=lab[..., 0])
    return int(pick.sum())


# ---------------------------------------------------------------- models

def missing_files():
    needed = [PERSON_MODEL, CCIP_FEATURES, CCIP_METRIC, CCIP_SETTINGS, PARTS_MODEL,
              CODE / "modules" / "semanticsam.py", SHIM / "utils" / "torch_utils.py", LIBS / "onnxruntime"]
    return [str(path) for path in needed if not path.exists()]


class Models:
    """Finds people, says who they are, and labels their hair and clothes."""

    def __init__(self, threshold=None):
        sys.path.insert(0, str(LIBS))
        import onnxruntime

        def session(path):
            return onnxruntime.InferenceSession(str(path), providers=["CPUExecutionProvider"])

        print("color lock: loading models...", flush=True)
        self.detector = session(PERSON_MODEL)
        self.extractor = session(CCIP_FEATURES)
        self.metric = session(CCIP_METRIC)
        self.threshold = threshold or json.loads(CCIP_SETTINGS.read_text())["threshold"]
        self.load_parser()

    def load_parser(self):
        import torch
        sys.path[:0] = [str(SHIM), str(CODE)]
        from modules.semanticsam import SemanticSam
        model = SemanticSam(class_num=len(PARTS))
        state = torch.load(PARTS_MODEL, map_location="cpu", weights_only=True)  # weights only: runs no code
        state = state.get("state_dict", state)
        result = model.load_state_dict(state, strict=False)
        if len(result.missing_keys) > 10:
            raise RuntimeError("the segmentation weights do not fit the code, first missing: %s"
                               % ", ".join(result.missing_keys[:5]))
        if result.missing_keys or result.unexpected_keys:
            print("color lock: weights not matched: %s" % (result.missing_keys + result.unexpected_keys)[:12])
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.parser = model.eval().to(self.device)

    def people(self, picture, confidence=0.3, overlap=0.5):
        """Boxes (x0, y0, x1, y1) around each character in the picture."""
        meta = self.detector.get_inputs()[0]
        height, width = meta.shape[2:4]
        if not (isinstance(height, int) and isinstance(width, int)):
            scale = 640 / max(picture.size)
            width, height = (int(np.ceil(side * scale / 32)) * 32 for side in picture.size)
        data = np.asarray(picture.resize((width, height), Image.BILINEAR), np.float32).transpose(2, 0, 1)[None] / 255
        output = self.detector.run(None, {meta.name: data})[0][0]  # rows: center x, center y, width, height, score
        if output.shape[0] != 5:
            raise RuntimeError("unexpected person detector output %s" % (output.shape,))
        x, y, w, h, score = output[:, output[4] > confidence]
        boxes = np.stack([x - w / 2, y - h / 2, x + w / 2, y + h / 2], axis=1)
        boxes *= np.array([picture.width / width, picture.height / height] * 2)
        kept = []
        for i in score.argsort()[::-1]:
            if all(_iou(boxes[i], boxes[j]) <= overlap for j in kept):
                kept.append(i)
        limit = [picture.width, picture.height] * 2
        return [tuple(int(v) for v in np.clip(np.rint(boxes[i]), 0, limit)) for i in kept]

    def features(self, picture):
        data = np.asarray(picture.resize((384, 384), Image.BILINEAR), np.float32) / 255
        data = (data - (0.48145466, 0.4578275, 0.40821073)) / (0.26862954, 0.26130258, 0.27577711)
        return self.extractor.run(["output"], {"input": data.transpose(2, 0, 1)[None].astype(np.float32)})[0][0]

    def differences(self, feature, others):
        """How unlike the character in "feature" is from each of the others: small means the same one."""
        batch = np.stack([feature] + others).astype(np.float32)
        return self.metric.run(["output"], {"input": batch})[0][0][1:]

    def parts(self, picture):
        """An array the size of the picture: the index in PARTS of every pixel, -1 for background."""
        import torch
        array = np.array(picture.convert("RGB"))
        while True:
            try:
                with torch.inference_mode(), torch.autocast(self.device, enabled=self.device == "cuda"):
                    scores = self.parser.inference(array)[0]
                    best = scores.float().max(dim=0)
                    labels = torch.where(best.values > 0, best.indices, -1)
                return labels.cpu().numpy().astype(np.int8)
            except torch.cuda.OutOfMemoryError:
                print("color lock: not enough graphics memory, using the processor instead (slow)", flush=True)
                self.parser.to("cpu")
                self.device = "cpu"
                torch.cuda.empty_cache()


def _iou(a, b):
    width = max(min(a[2], b[2]) - max(a[0], b[0]), 0)
    height = max(min(a[3], b[3]) - max(a[1], b[1]), 0)
    shared = width * height
    total = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - shared
    return shared / total if total > 0 else 0


# ---------------------------------------------------------------- the pages

def character_name(path):
    """chef.png, chef 2.png and chef_3.png are all the chef."""
    return re.sub(r"[ _-]*\d+$", "", path.stem) or path.stem


def load_cast(paths, models, wanted):
    """Each character's face print and the colors their close-ups show."""
    cast = {}
    for path in paths:
        picture = Image.open(path).convert("RGB")
        entry = cast.setdefault(character_name(path), {"features": [], "pixels": {}, "colors": {}})
        entry["features"].append(models.features(picture))
        labels, lab = models.parts(picture), rgb_to_lab(np.asarray(picture))
        for part in wanted:
            entry["pixels"].setdefault(part, []).append(lab[labels == PARTS.index(part)])
    for entry in cast.values():
        for part, pixels in entry.pop("pixels").items():
            color = main_color(np.concatenate(pixels), eyes=part == "eyes")
            if color is not None:
                entry["colors"][part] = color
    return cast


def analyze(page, cast, models):
    """Find the characters on a page. Returns (who, owner, part): for each pixel which box and which part."""
    lab = rgb_to_lab(np.asarray(page))
    names = [name for name, entry in cast.items() for _ in entry["features"]]
    prints = [feature for entry in cast.values() for feature in entry["features"]]
    owner = np.full((page.height, page.width), -1, np.int16)
    part = np.full((page.height, page.width), -1, np.int8)
    who = []
    # biggest first, so someone standing in front takes their pixels back from the figure behind
    for box in sorted(models.people(page), key=lambda b: -(b[2] - b[0]) * (b[3] - b[1])):
        x0, y0, x1, y1 = box
        pad = round(0.04 * max(x1 - x0, y1 - y0))
        x0, y0 = max(x0 - pad, 0), max(y0 - pad, 0)
        x1, y1 = min(x1 + pad, page.width), min(y1 + pad, page.height)
        if min(x1 - x0, y1 - y0) < 48:
            continue
        crop = page.crop((x0, y0, x1, y1))
        differences = models.differences(models.features(crop), prints)
        best = int(np.argmin(differences))
        name = names[best] if differences[best] <= models.threshold else None
        labels = models.parts(crop)
        region = (slice(y0, y1), slice(x0, x1))
        # sleeves are often labelled as hands: cloth there of the top's color goes with the top
        top = main_color(lab[region][labels == PARTS.index("topwear")])
        if top is not None:
            sleeves = (labels == PARTS.index("handwear")) & same_color(lab[region], top, 14)
            labels[sleeves] = PARTS.index("topwear")
        found = labels >= 0
        part[region][found] = labels[found]
        owner[region][found] = len(who)
        who.append((name, box, float(differences[best])))
    return who, owner, part


def learned_color(seen):
    """The color the character has on most of their appearances, weighted by size."""
    colors = np.stack([color for color, _ in seen])
    sizes = np.array([size for _, size in seen], np.float32)
    distances = np.linalg.norm(colors[:, None] - colors[None], axis=2)
    return colors[(distances * sizes[None]).sum(axis=1).argmin()]


def lock_folder(colored, characters, masks=None, output=None, story_text="", parts=DEFAULT_PARTS,
                brightness=0.6, threshold=None, only=None):
    """Repaint every page in "colored". only limits it to pages with these file names (no extension)."""
    missing = missing_files()
    if missing:
        sys.exit("color lock files are missing, run get_lock_models.py first:\n  " + "\n  ".join(missing))
    wanted = [p.strip() for p in parts.split(",") if p.strip()]
    unknown = [p for p in wanted if p not in PARTS]
    if unknown:
        sys.exit("lock_parts has unknown names: %s" % ", ".join(unknown))
    pages = sorted(p for p in Path(colored).iterdir() if p.is_file() and p.suffix.lower() in IMAGES
                   and p.stem != "overview" and (only is None or p.stem in only))
    if not pages:
        sys.exit("no colored pages in %s" % colored)
    if not characters:
        sys.exit("the color lock needs a characters folder with one close-up per character")
    output = Path(output) if output else Path(colored) / "locked"
    output.mkdir(parents=True, exist_ok=True)

    models = Models(threshold)
    cast = load_cast(characters, models, wanted)
    written = story.character_colors(story_text, list(cast))

    # first look at every page, so that colors a close-up lacks can be learned from the whole story
    looked, seen = [], {}
    for number, path in enumerate(pages, 1):
        print("color lock: reading %d/%d %s" % (number, len(pages), path.name), flush=True)
        page = Image.open(path).convert("RGB")
        who, owner, part = analyze(page, cast, models)
        lab = rgb_to_lab(np.asarray(page))
        for i, (name, _, _) in enumerate(who):
            for p in wanted if name else []:
                pixels = lab[(owner == i) & (part == PARTS.index(p))]
                color = main_color(pixels, eyes=p == "eyes")
                if color is not None:
                    seen.setdefault((name, p), []).append((color, len(pixels)))
        looked.append((path, who, owner, part))

    palette = {}
    for name, entry in cast.items():
        for p in wanted:
            if p in written.get(name, {}):
                palette[name, p] = (rgb_to_lab(np.array(written[name][p])), "story")
            elif p in entry["colors"]:
                palette[name, p] = (entry["colors"][p], "close-up")
            elif (name, p) in seen:
                palette[name, p] = (learned_color(seen[name, p]), "most pages")

    report = ["colors used:"]
    for (name, p), (color, source) in palette.items():
        report.append("  %s %s: #%02x%02x%02x (from %s)" % ((name, p) + tuple(lab_to_rgb(color)) + (source,)))

    for path, who, owner, part in looked:
        page = Image.open(path).convert("RGB")
        original = np.asarray(page)
        lab = rgb_to_lab(original)
        painted = lab.copy()
        keep = np.zeros(owner.shape, bool)  # speech bubbles and lettering stay as they are
        saved = Path(masks) / (path.stem + ".png") if masks else None
        if saved and saved.exists():
            keep = np.asarray(Image.open(saved).convert("L").resize(page.size)) > 127
        report.append("\n%s" % path.name)
        if not who:
            report.append("  no characters found")
        for i, (name, box, difference) in enumerate(who):
            changed = []
            for p in wanted if name else []:
                mask = (owner == i) & (part == PARTS.index(p)) & ~keep
                source = main_color(lab[mask], eyes=p == "eyes")
                if source is None or (name, p) not in palette:
                    continue
                target = palette[name, p][0]
                gap = float(np.linalg.norm(target - source))
                if gap < 4:
                    continue
                ys, xs = np.nonzero(mask)
                area = (slice(max(ys.min() - 2, 0), ys.max() + 3), slice(max(xs.min() - 2, 0), xs.max() + 3))
                view = painted[area]
                if repaint(view, mask[area], source, target, brightness):
                    changed.append("%s (%.0f)" % (p, gap))
            report.append("  %s at %s, difference %.3f: %s" % (
                name or "unknown person, left alone", box, difference,
                "changed " + ", ".join(changed) if changed else "nothing to change"))
        # only repainted pixels are converted back, so the rest of the page stays exactly as it was
        moved = np.abs(painted - lab).max(axis=2) > 0.05
        result = original.copy()
        result[moved] = lab_to_rgb(painted[moved])
        Image.fromarray(result).save(output / (path.stem + ".png"))

    (output / "report.txt").write_text("\n".join(report) + "\n", encoding="utf-8")
    print("color lock: saved to %s" % output)


def free_comfy(server):
    """Ask ComfyUI to give the graphics memory back before loading the segmentation model."""
    try:
        body = json.dumps({"unload_models": True, "free_memory": True}).encode()
        urllib.request.urlopen(urllib.request.Request(server + "/free", body, {"Content-Type": "application/json"}),
                               timeout=30)
        time.sleep(8)
    except OSError:
        pass  # ComfyUI is not running, so it holds no memory


def options(saved):
    """The color lock settings from config.ini."""
    threshold = saved.get("match_threshold", "").strip()
    return dict(parts=saved.get("lock_parts", "").strip() or DEFAULT_PARTS,
                brightness=float(saved.get("lock_brightness", "").strip() or 0.6),
                threshold=float(threshold) if threshold else None)


def main():
    parser = argparse.ArgumentParser(description="Lock each character's colors across colored pages.")
    parser.add_argument("--colored", type=Path, help="folder of colored pages (default: output_folder)")
    parser.add_argument("--output", type=Path, help="where to save (default: <colored>\\locked)")
    parser.add_argument("--config", type=Path, default=HERE / "config.ini")
    args = parser.parse_args()

    config = configparser.ConfigParser(interpolation=None)
    config.read(args.config, encoding="utf-8-sig")
    saved = config["settings"] if "settings" in config else {}

    def folder(key):
        value = saved.get(key, "").strip().strip('"')
        return Path(value) if value else None

    target = folder("output_folder")
    colored = args.colored or target
    if not colored or not colored.is_dir():
        sys.exit("folder of colored pages not found: %s" % colored)
    cast = folder("characters")
    if not cast or not cast.is_dir():
        sys.exit("set 'characters =' in %s to a folder of close-ups" % args.config)
    characters = sorted(p for p in cast.iterdir() if p.suffix.lower() in IMAGES)
    masks = colored / "masks"
    if not masks.is_dir() and target:
        masks = target / "masks"
    source = folder("input_folder")
    only = {p.stem for p in source.iterdir() if p.suffix.lower() in IMAGES} if source and source.is_dir() else None
    if only and not any(p.stem in only for p in colored.iterdir()):
        only = None  # this folder is not the colored version of input_folder
    text = story.read_story(folder("story")) or saved.get("theme", "").strip()
    free_comfy("http://127.0.0.1:8188")
    lock_folder(colored, characters, masks, args.output, text, only=only, **options(saved))


if __name__ == "__main__":
    main()
