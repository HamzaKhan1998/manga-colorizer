# Manga colorizer

Colors a folder of black-and-white manga pages on your own PC with ComfyUI. No paid service is used.
No manga pages, pictures or model files are included here.

- [How it works](#how-it-works)
- [Setup](#setup)
- [Running it](#running-it)
- [Reference pictures](#reference-pictures)
- [Settings](#settings)
- [What each file does](#what-each-file-does)
- [Challenges we faced](#challenges-we-faced)

## How it works

1. A detector marks speech bubbles and captions.
2. FLUX.2 klein 9B colors the page, copying colors from your reference pictures.
3. `keep_art.py` takes only the model's colors and lays your original page over them, so lines,
   screentones and lettering stay as drawn.

Tested on Windows 11 with an RTX 5050 (8 GB) and 16 GB RAM: about 3.4 minutes a page with one face
picture, 4.5 minutes with four.

## Setup

### 1. ComfyUI

Get the Windows portable version of [ComfyUI](https://github.com/comfyanonymous/ComfyUI) (a current
version, with FLUX.2 support). This tool runs on the Python that comes with it.

It is expected at `C:\AI\ComfyUI_windows_portable`. If yours is elsewhere, change the path in **both**
`run.bat` and `auto_color.py` (the `COMFY` line).

### 2. Models (about 19 GB)

Put each file in the matching folder under `ComfyUI\models`:

| Folder | File | Size | Where to get it |
|---|---|---|---|
| `diffusion_models` | `flux-2-klein-base-9b-fp8.safetensors` | 9.6 GB | [black-forest-labs](https://huggingface.co/black-forest-labs/FLUX.2-klein-base-9b-fp8/tree/main) (sign in and accept the license first) |
| `text_encoders` | `qwen_3_8b_fp8mixed.safetensors` | 8.7 GB | [Comfy-Org](https://huggingface.co/Comfy-Org/flux2-klein-9B/tree/main/split_files/text_encoders) |
| `vae` | `flux2-vae.safetensors` | 336 MB | [Comfy-Org](https://huggingface.co/Comfy-Org/flux2-klein-9B/tree/main/split_files/vae) |
| `loras` | `manga_colorization.safetensors` | 166 MB | [thedeoxen](https://huggingface.co/thedeoxen/FLUX.2-klein-9B-manga-colorization-by-reference-LORA/tree/main) |

The FLUX.2 klein model is under a **non-commercial license**.

### 3. Speech bubble detector

Make a folder named `detector` next to these scripts. From
[ogkalu/comic-text-and-bubble-detector](https://huggingface.co/ogkalu/comic-text-and-bubble-detector/tree/main),
put these three files in it: `config.json`, `model.safetensors`, `preprocessor_config.json`.

### 4. Your folders

Next to the scripts, make:

- `input` for your black-and-white pages (jpg, png or webp)
- `characters` for colored face pictures, then set `characters = characters` in `config.ini`

The `output` folder is created for you.

## Running it

**Check the setup first.** This needs no ComfyUI and colors nothing. In a terminal opened in this
folder:

```
.\run.bat --preview
```

Look in `output\mask_preview`: the areas in red will be kept as printed.

**Color your pages.** Start ComfyUI, then double-click `run.bat`. Results go to `output`.

- Pages already in `output` are skipped. To redo one, delete it, change `seed` and run again.
- Speech bubble masks are in `output\masks`; white means "keep the original". You can correct them in
  Paint and run again.
- Use a different `output_folder` for each story.

## Reference pictures

The model copies colors from pictures, which works much better than describing them.

- One colored face per character held colors better than one whole page.
- Keep objects out of face pictures; they can get painted into pages.
- Whole colored pages can go in a `reference_pages` folder (set it in `config.ini`). If one has the
  same name as an input page, that page uses it together with the face pictures. Otherwise, when
  `reference_pages` has pictures, they are used instead of the faces.
- With neither, the first colored page becomes the reference for the rest.

## Settings

All in `config.ini`, each with a comment. The main ones:

| Setting | Meaning |
|---|---|
| `theme` | Short text about lighting and mood |
| `story` | A text file describing the story, used instead of `theme` |
| `characters`, `reference_pages`, `reference` | Where the colors come from |
| `keep_art` | `yes` keeps your original drawing |
| `keep_captions` | `yes` also protects lettering over artwork |
| `seed` | Change it to get a different coloring |
| `palette_file` | Optional JSON file whose text is added to the prompt |

A `palette_file` looks like this:

```json
{"flux_instruction": "Keep skin tones warm and even across all panels."}
```

Settings that mattered: 20 steps, cfg 5, euler, page at about 1 megapixel.

**Old SDXL mode** (`engine = sdxl`) is faster but changes colors from page to page. It also needs
[Illustrious-XL-v1.0.safetensors](https://huggingface.co/OnomaAIResearch/Illustrious-XL-v1.0/tree/main)
in `models\checkpoints`, and a lineart anime ControlNet for it, saved as
`models\controlnet\Illustrious-xl__lineart_anime.safetensors` (no download link is recorded here).

## What each file does

| File | Purpose |
|---|---|
| `run.bat` | Starts a run |
| `config.ini` | Settings |
| `auto_color.py` | Main program: masks bubbles and sends each page to ComfyUI |
| `keep_art.py` | Lays the original page over the model's colors. Also runs alone: `--pages <originals> --colored <colored>` |
| `story.py` | Reads the story text |
| `palette_lock.py` | Reads the palette file |
| `color_lock.py` | Optional color matching pass, off by default |
| `get_lock_models.py` | Downloads about 1.4 GB for the color matching pass |
| `lock_shim/` | Small helper code the color matching pass needs |
| `find_faces.py` | **Unfinished and untested**: meant to find and crop faces automatically |

## Challenges we faced

No model was trained. Every improvement came from the choice of models, settings, reference pictures
and clean-up steps.

| Challenge | What happened | What we did |
|---|---|---|
| Weak first approach | SDXL with a lineart ControlNet gave poor results, and colors changed from page to page | Switched to FLUX.2 klein 9B with a manga colorization LoRA |
| Colors drifting | The same character was colored differently on different pages | One colored face picture per character. A combined character sheet, more steps and panel-by-panel coloring were all worse |
| Art being redrawn | The model repaints the whole page and changed what was drawn | Built `keep_art.py`: only the colors are taken and the original page is laid on top |
| Soft dark edges | Black areas could leave soft edges in the colors | Colors are read from paper a little way inside the ink |
| Objects leaking in | An object in a face picture was painted elsewhere on a page | Cropped the picture to the face only |
| Text leaking in | Objects and scenery named in the prompt appeared in panels where they did not belong (likely cause, not proven) | Prompt kept to light and mood |
| Colors spilling | Clothing colors written in the prompt ended up on other people | Removed clothing colors from the prompt |
| Detailed descriptions backfiring | Describing characters and scenes gave redrawn panels and wrong colors | Colored with unnamed face pictures and no descriptions, which was much better |
| Speech bubbles and lettering | These have to stay as printed | A bubble detector makes a mask for each page, which can be corrected in Paint |
| Automatic color matching | Repainting hair and clothes to match left blotches on faces | Turned off (`color_lock = no`) |

Still not solved:

- Skin, clothing and eye shades differ between some panels.
- Solid black areas stay black, so black-inked hair gets no color.
- Finding and cropping faces automatically is not finished.
