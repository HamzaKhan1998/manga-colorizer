"""Mask speech bubbles and color every manga page in a folder with ComfyUI.

Easiest: set the folder in config.ini, then double-click run.bat.

    python auto_color.py FOLDER --preview        only draw the detected bubbles
    python auto_color.py FOLDER                  color every page
    python auto_color.py FOLDER --prompt "..."   add character or scene colors

To correct a mask, open FOLDER/masks/<page>.png in Paint: paint black over
anything wrongly detected, white over missed text, save, then run again.

ComfyUI must be running for coloring. Results go to output_folder from
config.ini (or --output), and to FOLDER/colored if neither is set.

Two colorizers (engine = in config.ini):
  flux  FLUX.2 klein 9B copies colors from one reference picture, so pages stay alike. Slow.
  sdxl  Illustrious + lineart ControlNet. Quick, but colors change from page to page.
Both follow the story file (story = in config.ini), or the "theme" line while that file is empty.
A page_themes file gives chosen pages their own theme, such as night lighting for one scene.
With "color_lock = yes", color_lock.py then repaints each character the same on every page.
"""
import argparse, configparser, functools, hashlib, json, math, os, shutil, sys, time, urllib.request
from pathlib import Path

import numpy as np
from PIL import Image, ImageChops, ImageFilter
from scipy import ndimage

sys.path.insert(0, str(Path(__file__).resolve().parent))  # ComfyUI's Python does not do this by itself
import color_lock, story
from keep_art import keep_art

PORTABLE = Path(os.environ.get("COMFYUI_PORTABLE", r"C:\AI\ComfyUI_windows_portable"))
COMFY = PORTABLE / "ComfyUI"
SERVER = "http://127.0.0.1:8188"
DETECTOR = Path(__file__).with_name("detector")
CREAM = (253, 244, 232)  # warm paper color for the bubbles
CHECKPOINT = "Illustrious-XL-v1.0.safetensors"
CONTROLNET = "Illustrious-xl__lineart_anime.safetensors"
KLEIN_FILES = {"diffusion_models": "flux-2-klein-base-9b-fp8.safetensors",
               "text_encoders": "qwen_3_8b_fp8mixed.safetensors",
               "vae": "flux2-vae.safetensors",
               "loras": "manga_colorization.safetensors"}

PROMPT = ("masterpiece, best quality, official art, anime coloring, official colored manga, "
          "cel shading, vibrant colors, natural skin tones, clear blue sky, green foliage")
NEGATIVE = ("nsfw, worst quality, low quality, text, letters, monochrome, greyscale, grey skin, neon, blurry")


@functools.lru_cache(maxsize=None)
def load_detector():
    """A trained model from huggingface.co/ogkalu/comic-text-and-bubble-detector, run on the CPU."""
    if not (DETECTOR / "model.safetensors").exists():
        sys.exit("the detector files are missing from %s" % DETECTOR)
    print("loading the bubble detector...", flush=True)
    from transformers import RTDetrImageProcessor, RTDetrV2ForObjectDetection, logging
    logging.disable_progress_bar()
    processor = RTDetrImageProcessor.from_pretrained(DETECTOR, local_files_only=True)
    model = RTDetrV2ForObjectDetection.from_pretrained(DETECTOR, local_files_only=True).eval()
    return processor, model


def find_boxes(page):
    """Return (kind, (x0, y0, x1, y1)) for each bubble, text_bubble and text_free found."""
    import torch
    processor, model = load_detector()
    with torch.no_grad():
        outputs = model(**processor(images=page, return_tensors="pt"))
    found = processor.post_process_object_detection(
        outputs, target_sizes=[(page.height, page.width)], threshold=0.35)[0]
    return [(model.config.id2label[int(label)], tuple(round(v) for v in box.tolist()))
            for label, box in zip(found["labels"], found["boxes"])]


def detect_bubbles(page, captions=True, rim=5):
    """Return a boolean mask of the areas that should keep the original lettering.

    rim is how far a bubble reaches past its white paper, in pixels: 5 takes in the original outline,
    0 keeps only the inside, so the colorizer's own outline shows.
    """
    grey = np.asarray(page.convert("L"))
    mask = np.zeros(grey.shape, bool)

    def around(box, pad):
        x0, y0, x1, y1 = box
        return (slice(max(y0 - pad, 0), y1 + pad), slice(max(x0 - pad, 0), x1 + pad))

    # "bubble" sorts first, so the traced shapes exist before the text boxes are checked
    for kind, box in sorted(find_boxes(page)):
        if kind == "bubble":
            # trace the real shape: the biggest white area inside the box is the bubble's paper
            area = around(box, 6)
            labels, count = ndimage.label(ndimage.binary_erosion(grey[area] >= 232, np.ones((3, 3))))
            if count:
                paper = labels == np.bincount(labels.ravel())[1:].argmax() + 1
                paper = ndimage.binary_fill_holes(paper)
                mask[area] |= ndimage.binary_dilation(paper, iterations=rim) if rim else paper
        elif kind == "text_bubble":
            # a fallback for text whose bubble was not traced; otherwise its square corners would show
            if mask[around(box, 0)].mean() < 0.6:
                mask[around(box, 3)] = True
        elif captions:
            # text over artwork: keep the letter shapes, not the artwork between and behind them.
            # Letters are solid dark or light shapes that do not run off the edge of the box;
            # screentone dots are too small to count.
            area = around(box, 10)
            letters = np.zeros(grey[area].shape, bool)
            for strong in (grey[area] < 60, grey[area] > 225):
                labels, _ = ndimage.label(strong)
                sizes = np.bincount(labels.ravel())
                sizes[0] = 0
                sizes[np.concatenate([labels[0], labels[-1], labels[:, 0], labels[:, -1]])] = 0
                letters |= (sizes >= 25)[labels]
            mask[area] |= ndimage.binary_dilation(letters, iterations=3)

    return mask


def target_size(width, height):
    """Keep the page shape at about 1.67 megapixels, in multiples of 16."""
    scale = (1088 * 1536 / (width * height)) ** 0.5
    return (round(width * scale / 16) * 16, round(height * scale / 16) * 16)


def graph(name, size, prompt, negative, seed):
    def ref(node, slot=0):
        return [node, slot]
    wh = dict(width=size[0], height=size[1])
    scale = dict(upscale_method="lanczos", crop="disabled", **wh)
    nodes = {
        "latent": ("EmptyLatentImage", dict(batch_size=1, **wh)),
        "ckpt": ("CheckpointLoaderSimple", dict(ckpt_name=CHECKPOINT)),
        "pos": ("CLIPTextEncode", dict(text=prompt, clip=ref("ckpt", 1))),
        "neg": ("CLIPTextEncode", dict(text=negative, clip=ref("ckpt", 1))),
        "page": ("LoadImage", dict(image=name + "_masked.png")),
        "pages": ("ImageScale", dict(image=ref("page"), **scale)),
        "tint": ("LoadImage", dict(image=name + "_lettering.png")),
        "tints": ("ImageScale", dict(image=ref("tint"), **scale)),
        "lines": ("ImageInvert", dict(image=ref("pages"))),
        "cn": ("ControlNetLoader", dict(control_net_name=CONTROLNET)),
        "apply": ("ControlNetApplyAdvanced", dict(positive=ref("pos"), negative=ref("neg"), control_net=ref("cn"),
                                                  image=ref("lines"), strength=0.85, start_percent=0.0,
                                                  end_percent=0.95)),
        "sample": ("KSamplerAdvanced", dict(model=ref("ckpt"), positive=ref("apply"), negative=ref("apply", 1),
                                            latent_image=ref("latent"), add_noise="enable", noise_seed=seed,
                                            steps=25, cfg=6, sampler_name="euler_ancestral", scheduler="normal",
                                            start_at_step=0, end_at_step=25, return_with_leftover_noise="disable")),
        "decode": ("VAEDecode", dict(samples=ref("sample"), vae=ref("ckpt", 2))),
        "blend": ("ImageBlend", dict(image1=ref("decode"), image2=ref("pages"), blend_factor=0.2,
                                     blend_mode="multiply")),
        "paste": ("ImageCompositeMasked", dict(destination=ref("blend"), source=ref("tints"), mask=ref("page", 1),
                                               x=0, y=0, resize_source=True)),
        "save": ("SaveImage", dict(images=ref("paste"), filename_prefix=name)),
    }
    return {k: {"class_type": c, "inputs": i} for k, (c, i) in nodes.items()}


def klein_size(width, height):
    """About 1 megapixel, the size the klein model works best at, in multiples of 16."""
    scale = (1024 * 1024 / (width * height)) ** 0.5
    return (round(width * scale / 16) * 16, round(height * scale / 16) * 16)


def klein_graph(name, page, references, prompt, seed, steps=20, cfg=5.0):
    """page and each of the references are (file name in ComfyUI input, size)."""
    def ref(node, slot=0):
        return [node, slot]

    size = page[1]
    nodes = {
        "unet": ("UNETLoader", dict(unet_name=KLEIN_FILES["diffusion_models"], weight_dtype="default")),
        "lora": ("LoraLoaderModelOnly", dict(model=ref("unet"), lora_name=KLEIN_FILES["loras"], strength_model=1.0)),
        "clip": ("CLIPLoader", dict(clip_name=KLEIN_FILES["text_encoders"], type="flux2")),
        "vae": ("VAELoader", dict(vae_name=KLEIN_FILES["vae"])),
        "pos": ("CLIPTextEncode", dict(text=prompt, clip=ref("clip"))),
        "neg": ("CLIPTextEncode", dict(text="", clip=ref("clip"))),
    }
    positive, negative = ref("pos"), ref("neg")
    # the page to color is the first reference image, the colors to copy follow it
    for tag, image in [("page", page)] + [("colors%d" % i, r) for i, r in enumerate(references)]:
        nodes[tag] = ("LoadImage", dict(image=image[0]))
        nodes[tag + "_size"] = ("ImageScale", dict(image=ref(tag), upscale_method="lanczos", crop="disabled",
                                                   width=image[1][0], height=image[1][1]))
        nodes[tag + "_latent"] = ("VAEEncode", dict(pixels=ref(tag + "_size"), vae=ref("vae")))
        nodes[tag + "_pos"] = ("ReferenceLatent", dict(conditioning=positive, latent=ref(tag + "_latent")))
        nodes[tag + "_neg"] = ("ReferenceLatent", dict(conditioning=negative, latent=ref(tag + "_latent")))
        positive, negative = ref(tag + "_pos"), ref(tag + "_neg")
    nodes.update({
        "latent": ("EmptyFlux2LatentImage", dict(width=size[0], height=size[1], batch_size=1)),
        "sigmas": ("Flux2Scheduler", dict(steps=steps, width=size[0], height=size[1])),
        "guider": ("CFGGuider", dict(model=ref("lora"), positive=positive, negative=negative, cfg=cfg)),
        "sampler": ("KSamplerSelect", dict(sampler_name="euler")),
        "noise": ("RandomNoise", dict(noise_seed=seed)),
        "sample": ("SamplerCustomAdvanced", dict(noise=ref("noise"), guider=ref("guider"), sampler=ref("sampler"),
                                                 sigmas=ref("sigmas"), latent_image=ref("latent"))),
        "decode": ("VAEDecode", dict(samples=ref("sample"), vae=ref("vae"))),
        "save": ("SaveImage", dict(images=ref("decode"), filename_prefix=name)),
    })
    return {k: {"class_type": c, "inputs": i} for k, (c, i) in nodes.items()}


def fit_area(width, height, area):
    """Scale to about this many pixels, in multiples of 16."""
    scale = (area / (width * height)) ** 0.5
    return (max(round(width * scale / 16), 1) * 16, max(round(height * scale / 16), 1) * 16)


def color_with_klein(args, name, page, mask, reference, page_key=None, theme=None, raw_target=None):
    """Color one page, copying colors from the reference pictures, and keep the original lettering.

    theme replaces args.theme for this page. raw_target, if given, is where the model's own picture is
    saved before the original art is put back.
    """
    theme = args.theme if theme is None else theme
    page.save(COMFY / "input" / (name + "_page.png"))
    # one small close-up per character; a whole colored page needs more room for its colors to carry
    matched = next((p for p in args.reference_pages
                    if page_key and p.stem.casefold() == page_key.casefold()), None)
    face_area = args.character_size ** 2
    if matched:
        # A matching page provides the strongest layout and color reference.
        sources = [(matched, 768 * 768)]
        sources += [(p, face_area) for p in args.characters]
    elif args.characters:
        # Without a matching page, the characters still need their own pictures.
        sources = [(p, face_area) for p in args.characters]
    else:
        sources = [(p, 768 * 768) for p in args.reference_pages]
    if not sources and reference:
        sources = [(reference, 1024 * 1024)]
    colors = []
    for number, (source, area) in enumerate(sources):
        picture = Image.open(source).convert("RGB")
        size = fit_area(picture.width, picture.height, area)
        saved = "%s_reference%d.png" % (name, number)
        picture.resize(size, Image.LANCZOS).save(COMFY / "input" / saved)
        colors.append((saved, size))
    prompt = "mngclranm" + (", " + theme if theme else "")
    if args.palette:
        instruction = args.palette.get('flux_instruction', '').strip()
        if instruction:
            prompt += ', ' + instruction
    made = run(klein_graph(name, (name + "_page.png", klein_size(*page.size)), colors, prompt, args.seed,
                           steps=args.steps, cfg=args.cfg))
    if raw_target:
        shutil.copy(made, raw_target)
    if args.keep_art:  # only the colors are taken: the drawing stays the page's own
        return keep_art(page, Image.open(made), mask)
    size = target_size(*page.size)
    alpha = Image.fromarray((mask * 255).astype(np.uint8)).resize(size, Image.BILINEAR)
    alpha = alpha.filter(ImageFilter.GaussianBlur(1))
    colored = Image.open(made).convert("RGB").resize(size, Image.LANCZOS)
    lettering = ImageChops.multiply(page.resize(size, Image.LANCZOS), Image.new("RGB", size, CREAM))
    return Image.composite(lettering, colored, alpha)


def run(job):
    body = json.dumps({"prompt": job}).encode()
    request = urllib.request.Request(SERVER + "/prompt", body, {"Content-Type": "application/json"})
    job_id = json.load(urllib.request.urlopen(request))["prompt_id"]
    while True:
        history = json.load(urllib.request.urlopen(SERVER + "/history/" + job_id))
        if job_id in history:
            images = history[job_id]["outputs"].get("save", {}).get("images")
            if not images:
                errors = [m[1].get("exception_message", "") for m in history[job_id].get("status", {}).get("messages", [])
                          if m[0] == "execution_error"]
                raise RuntimeError("ComfyUI failed: %s" % ("; ".join(errors) or "see its console window"))
            return COMFY / "output" / images[0]["subfolder"] / images[0]["filename"]
        time.sleep(3)


def read_settings():
    """Command-line options win over config.ini, which sits next to this script."""
    args = argparse.ArgumentParser(description="Color a folder of manga pages.")
    args.add_argument("folder", type=Path, nargs="?")
    args.add_argument("--output", type=Path, help="where the colored pages go")
    args.add_argument("--config", type=Path, default=Path(__file__).with_name("config.ini"))
    args.add_argument("--preview", action="store_true", help="only draw the detected bubbles")
    args.add_argument("--refresh-masks", action="store_true",
                      help="regenerate masks, replacing any manually edited masks")
    args.add_argument("--prompt", help="extra words, such as character colors")
    args.add_argument("--seed", type=int)
    args = args.parse_args()

    config = configparser.ConfigParser(interpolation=None)
    config.read(args.config, encoding="utf-8-sig")
    saved = config["settings"] if "settings" in config else {}
    def path_setting(key):
        return saved.get(key, "").strip().strip('"')

    # a folder given on the command line does not borrow the output folder from config.ini
    if args.folder is None:
        if not path_setting("input_folder"):
            sys.exit("set 'input_folder =' in %s" % args.config)
        args.folder = Path(path_setting("input_folder"))
        if args.output is None and path_setting("output_folder"):
            args.output = Path(path_setting("output_folder"))
    if not args.folder.is_dir():
        sys.exit("folder not found: %s" % args.folder)
    if args.output is not None and args.output.resolve() == args.folder.resolve():
        sys.exit("the output folder must be different from the input folder")
    args.preview = args.preview or saved.get("preview_only", "no").strip().lower() in ("yes", "true", "1")
    story_file = Path(path_setting("story")) if path_setting("story") else None
    if story_file and not story_file.is_file():
        sys.exit("story file not found: %s" % story_file)
    theme = story.read_story(story_file) or saved.get("theme", "").strip() or saved.get("extra_prompt", "").strip()
    args.theme = theme if args.prompt is None else args.prompt
    args.engine = saved.get("engine", "").strip().lower() or "flux"
    if args.engine not in ("flux", "sdxl"):
        sys.exit("engine must be flux or sdxl")
    args.page_themes_file = Path(path_setting("page_themes")) if path_setting("page_themes") else None
    if args.page_themes_file and not args.page_themes_file.is_file():
        sys.exit("page_themes file not found: %s" % args.page_themes_file)

    def number(key, default, kind, least):
        text = saved.get(key, "").strip()
        if not text:
            return default
        try:
            value = kind(text)
        except ValueError:
            sys.exit("%s must be a number, not %r" % (key, text))
        if not math.isfinite(value):
            sys.exit("%s must be a finite number" % key)
        if value < least:
            sys.exit("%s must be at least %s" % (key, least))
        return value

    args.steps = number("steps", 20, int, 1)
    args.cfg = number("cfg", 5.0, float, 1.0)
    args.character_size = number("character_size", 384, int, 64)
    args.reference = Path(path_setting("reference")) if path_setting("reference") else None
    if args.reference and not args.reference.is_file():
        sys.exit("reference picture not found: %s" % args.reference)
    def pictures(key):
        if not path_setting(key):
            return []
        folder = Path(path_setting(key))
        if not folder.is_dir():
            sys.exit("%s folder not found: %s" % (key, folder))
        return sorted(p for p in folder.iterdir() if p.suffix.lower() in (".jpg", ".jpeg", ".png", ".webp"))

    args.characters = pictures("characters")
    args.reference_pages = pictures("reference_pages")
    args.color_lock = saved.get("color_lock", "no").strip().lower() in ("yes", "true", "1")
    if story_file and not args.color_lock and args.prompt is None:
        print("Note: the full story is sent to the colorizer; use a short theme if colors spill.",
              file=sys.stderr)
    args.lock = color_lock.options(saved)
    args.story_text = args.theme
    if args.color_lock:  # the lock applies the characters' colors, the colorizer gets the rest
        args.theme = story.scene_text(args.theme, [color_lock.character_name(p) for p in args.characters])
    args.seed = int(saved.get("seed", 3003)) if args.seed is None else args.seed
    args.base_prompt = saved.get("prompt", "").strip() or PROMPT
    args.negative = saved.get("negative_prompt", "").strip() or NEGATIVE
    args.captions = saved.get("keep_captions", "yes").strip().lower() in ("yes", "true", "1")
    args.keep_art = saved.get("keep_art", "yes").strip().lower() in ("yes", "true", "1")
    args.palette = None
    if path_setting('palette_file'):
        import palette_lock
        palette_path = Path(path_setting('palette_file'))
        if not palette_path.is_absolute():
            palette_path = args.config.resolve().parent / palette_path
        args.palette = palette_lock.read_palette(palette_path)
    return args


def file_sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as source:
        for block in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def save_raw_manifest(raw, source, colored):
    """Record which source and normal output belong to a raw model picture."""
    manifest = {
        "version": 1,
        "source": file_sha256(source),
        "raw": file_sha256(raw),
        "colored": file_sha256(colored),
    }
    raw.with_suffix(".json").write_text(json.dumps(manifest, sort_keys=True) + "\n", encoding="utf-8")


def raw_is_current(raw, source, colored):
    """Reject raw generations that cannot be tied to the current source and output."""
    if not raw.is_file() or not Path(colored).is_file():
        return False
    try:
        manifest = json.loads(raw.with_suffix(".json").read_text(encoding="utf-8"))
        expected = {
            "version": 1,
            "source": file_sha256(source),
            "raw": file_sha256(raw),
            "colored": file_sha256(colored),
        }
        return manifest == expected
    except (OSError, ValueError, TypeError):
        return False


def main():
    args = read_settings()
    if args.color_lock and not args.preview:  # find out now, not after hours of coloring
        if color_lock.missing_files():
            sys.exit("color_lock = yes, but its files are missing: run get_lock_models.py first")
        if not args.characters:
            sys.exit("color_lock = yes needs a characters folder with one close-up per character")
    if not args.preview:
        try:
            urllib.request.urlopen(SERVER + "/system_stats", timeout=10)
        except OSError:
            sys.exit("ComfyUI is not running. Start it, then run this again.")
        if args.engine == "flux":
            missing = [n for d, n in KLEIN_FILES.items() if not (COMFY / "models" / d / n).exists()]
            if missing:
                sys.exit("model files missing from ComfyUI: %s" % ", ".join(missing))

    pages = sorted(p for p in args.folder.iterdir() if p.suffix.lower() in (".jpg", ".jpeg", ".png", ".webp"))
    if not pages:
        sys.exit("no pages found in %s" % args.folder)
    # with no output folder set, everything goes in subfolders of the input folder
    base = args.output or args.folder
    colored = args.output or args.folder / "colored"
    out = base / "mask_preview" if args.preview else colored
    out.mkdir(parents=True, exist_ok=True)
    masks = base / "masks"  # white = keep the original; edit these in Paint
    masks.mkdir(parents=True, exist_ok=True)
    print("found %d pages in %s" % (len(pages), args.folder))
    print("saving to %s" % out, flush=True)
    if args.engine == "flux" and not args.preview:
        print("copying colors from %d face close-ups and %d reference pages"
              % (len(args.characters), len(args.reference_pages)), flush=True)
    # the flux engine copies colors from one picture for the whole story
    sheet = args.reference or base / "reference" / "reference.png"
    # with keep_art, the model's own picture is kept too, so the color lock can work on it
    raw = base / "raw"
    if not args.preview and args.keep_art:
        raw.mkdir(exist_ok=True)
    themes = {}
    if not args.preview and args.page_themes_file:
        try:
            themes = story.page_themes(args.page_themes_file, [p.stem for p in pages])
        except ValueError as problem:
            sys.exit("%s, %s" % (args.page_themes_file, problem))
        print("%d pages have their own theme" % len(themes), flush=True)

    for number, path in enumerate(pages, 1):
        target = out / (path.stem + (".jpg" if args.preview else ".png"))
        if not args.preview and target.exists():
            print("%d/%d %s already colored, skipped" % (number, len(pages), path.name))
            if args.engine == "flux" and not sheet.exists():
                sheet.parent.mkdir(exist_ok=True)
                shutil.copy(target, sheet)
            continue
        note = "" if args.preview else (", several minutes" if args.engine == "flux" else ", about a minute")
        print("%d/%d %s working%s..." % (number, len(pages), path.name, note), flush=True)
        page = Image.open(path).convert("RGB")
        saved = masks / (path.stem + ".png")
        if args.refresh_masks or not saved.exists():
            found = detect_bubbles(page, args.captions, rim=0 if args.engine == "flux" else 5)
            Image.fromarray((found * 255).astype(np.uint8)).save(saved)
        mask = np.asarray(Image.open(saved).convert("L").resize(page.size)) > 127
        alpha = Image.fromarray((mask * 255).astype(np.uint8))

        if args.preview:
            red = Image.blend(page, Image.new("RGB", page.size, (255, 0, 0)), 0.55)
            Image.composite(red, page, alpha).save(target, quality=85)
            print("%d/%d %s done" % (number, len(pages), path.name), flush=True)
            continue
        theme = themes.get(path.stem, args.theme)
        raw_target = raw / (path.stem + ".png") if args.keep_art else None
        if args.engine == "flux":
            name = "auto_%s_%s" % (args.folder.name, path.stem)
            colored = color_with_klein(args, name, page, mask, sheet if sheet.exists() else None,
                                       page_key=path.stem, theme=theme, raw_target=raw_target)
            colored.save(target)
            if not sheet.exists():  # the first colored page sets the colors for the rest
                sheet.parent.mkdir(exist_ok=True)
                shutil.copy(target, sheet)
        else:
            name = "auto_%s_%s" % (args.folder.name, path.stem)
            rgba = page.copy()
            rgba.putalpha(Image.fromarray(((~mask) * 255).astype(np.uint8)))
            rgba.save(COMFY / "input" / (name + "_masked.png"))
            page.save(COMFY / "input" / (name + "_lettering.png"))
            prompt = args.base_prompt + (", " + theme if theme else "")
            made = run(graph(name, target_size(*page.size), prompt, args.negative, args.seed))
            if args.keep_art:
                shutil.copy(made, raw_target)
                with Image.open(made) as colored_page:
                    keep_art(page, colored_page, mask).save(target)
            else:
                shutil.copy(made, target)
        if raw_target is not None:
            save_raw_manifest(raw_target, path, target)
        print("%d/%d %s done" % (number, len(pages), path.name), flush=True)
    print("saved to", out)
    if args.color_lock and not args.preview:
        color_lock.free_comfy(SERVER)
        if not args.keep_art:
            color_lock.lock_folder(out, args.characters, masks, story_text=args.story_text,
                                   only={p.stem for p in pages}, **args.lock)
            return
        # The colored pages already carry the original drawing, so locking them and putting the drawing
        # back again would darken every gray tone a second time. Lock the model's own pictures instead,
        # then put the original drawing on them once, as the coloring did.
        ready = [p for p in pages
                 if raw_is_current(raw / (p.stem + ".png"), p, out / (p.stem + ".png"))]
        waiting = [p.name for p in pages if p not in ready]
        if waiting:
            print("color lock: no verified raw picture for %s (missing or changed since coloring). "
                  "Remove their colored pages and run again to lock them." % ", ".join(waiting), flush=True)
        if not ready:
            return
        color_lock.lock_folder(raw, args.characters, masks, output=out / "locked", story_text=args.story_text,
                               only={p.stem for p in ready}, **args.lock)
        for path in ready:
            locked = out / "locked" / (path.stem + ".png")
            if locked.exists():
                page = Image.open(path).convert("RGB")
                mask_path = masks / (path.stem + ".png")
                if mask_path.exists():
                    mask = Image.open(mask_path).convert("L")
                    bubbles = np.asarray(mask.resize(page.size)) > 127
                else:
                    bubbles = None
                    print("color lock: mask missing for %s; lettering will not receive exact mask protection" %
                          path.name, flush=True)
                with Image.open(locked) as repainted:
                    result = keep_art(page, repainted, bubbles)
                result.save(locked)


if __name__ == "__main__":
    main()
