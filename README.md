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

## Challenges we faced

No model was trained. Every improvement came from the choice of models, settings, reference
pictures and clean-up steps.

| Challenge | What happened | What we did |
|---|---|---|
| Weak first approach | SDXL with a lineart ControlNet gave poor results, and colors changed from page to page | Switched to FLUX.2 klein 9B with a manga colorization LoRA |
| Colors drifting | The same character was colored differently on different pages | One colored face picture per character. A combined character sheet, more steps and panel-by-panel coloring were all worse |
| Art being redrawn | The model repaints the whole page and changed what was drawn | Built `keep_art.py`: only the colors are taken and the original page is laid on top |
| Soft dark edges | Black areas could leave soft edges in the colors | Colors are read from paper a little way inside the ink |
| Objects leaking in | A report card in a face picture was painted onto a desk and a chair | Cropped the picture to the face only |
| Text leaking in | Objects and scenery named in the prompt appeared in panels, such as moons in day scenes (likely cause, not proven) | Prompt kept to light and mood |
| Colors spilling | Clothing colors written in the prompt ended up on other people | Removed clothing colors from the prompt |
| Detailed descriptions backfiring | Describing characters and scenes gave redrawn panels and wrong colors | Colored with unnamed face pictures and no descriptions, which was much better |
| Speech bubbles and lettering | These have to stay as printed | A bubble detector makes a mask for each page, which can be corrected in Paint |
| Automatic color matching | Repainting hair and clothes to match left blotches on faces | Turned off (`color_lock = no`) |

Still not solved:

- Skin, clothing and eye shades differ between some panels.
- Solid black areas stay black, so black-inked hair gets no color.
- Finding and cropping faces automatically is not finished.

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
