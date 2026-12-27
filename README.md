# Manga colorizer

Colors a folder of black-and-white manga pages on your own PC with ComfyUI. No paid service is used.
No manga pages, pictures or model files are included here.

## How it works

1. A detector marks speech bubbles and captions.
2. FLUX.2 klein 9B colors the page, copying colors from your reference pictures.
3. `keep_art.py` takes only the model's colors and lays your original page over them, so lines,
   screentones and lettering stay as drawn.

Tested on an RTX 5050 (8 GB) with 16 GB RAM: about 3.4 minutes a page with one face picture,
4.5 minutes with four.

## What you need

- ComfyUI portable at `C:\AI\ComfyUI_windows_portable` (change `COMFY` in `auto_color.py` if yours
  is elsewhere).
- In `ComfyUI\models`:

  | Folder | File |
  |---|---|
  | `diffusion_models` | `flux-2-klein-base-9b-fp8.safetensors` (non-commercial license) |
  | `text_encoders` | `qwen_3_8b_fp8mixed.safetensors` |
  | `vae` | `flux2-vae.safetensors` |
  | `loras` | `manga_colorization.safetensors` |

- In a `detector` folder here: `config.json`, `model.safetensors` and `preprocessor_config.json` from
  [ogkalu/comic-text-and-bubble-detector](https://huggingface.co/ogkalu/comic-text-and-bubble-detector).

## Use

1. Put your pages in `input`.
2. Put colored face pictures in `characters` (or whole colored pages in `reference_pages`) and name
   the folder in `config.ini`.
3. Start ComfyUI, then double-click `run.bat`.

Results go to `output`. Pages already there are skipped. To redo one, delete it, change `seed` and
run again. Speech bubble masks are in `output\masks`; white means "keep the original".

## Reference pictures

- One colored face per character held colors better than one whole page.
- Keep objects out of face pictures; they can get painted into pages.
- If a picture in `reference_pages` has the same name as an input page, that page uses it together
  with the face pictures. Otherwise, when `reference_pages` has pictures, they are used instead of
  the faces.

## Settings that mattered

- 20 steps, cfg 5, euler; page at about 1 megapixel.
- Keep the text prompt to light and mood. Clothing colors spilled onto other people, and objects or
  scenery named in the text could appear in panels.
- An older SDXL + lineart ControlNet method (`engine = sdxl`) changed colors from page to page.

## Extras

- `keep_art.py --pages <originals> --colored <colored>` applies the art-keeping step to pages colored
  earlier.
- Color lock (`color_lock = yes`, after `python get_lock_models.py`, about 1.4 GB) repaints hair and
  clothes to match. It left blotches on faces in testing.
- `find_faces.py` is meant to find and crop faces automatically. It is **unfinished and untested**.

## Known limits

- Skin, clothing and eye shades can still differ between panels.
- Solid black areas stay black.
- Face pictures are prepared by hand.
