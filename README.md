# Manga colorizer

Color a folder of black-and-white manga pages locally using ComfyUI. The default
engine uses FLUX.2 klein **Base 9B FP8** and a reference-guided manga LoRA.
No paid inference service is required. This repository contains no manga pages,
reference pictures or model weights.

## How it works

1. A local detector identifies speech bubbles and, optionally, lettering over art.
2. FLUX generates colors using the page and optional reference pictures.
3. With `keep_art = yes`, `keep_art.py` transfers the generated colors onto the
   original page at its original dimensions. It retains the drawing structure
   and screentones while adjusting grayscale intensities. Detected lettering
   regions are copied from the original.

Earlier tests on Windows 11, an RTX 5050 8 GB and 16 GB RAM reported about
3.4 minutes per page with one face reference and 4.5 minutes with four.
These are historical measurements. Runtime depends on page size, reference count,
memory offloading and hardware.

## Setup

### 1. ComfyUI and Python

Install the Windows portable version of [ComfyUI](https://github.com/comfyanonymous/ComfyUI)
with FLUX.2 support. The scripts use its bundled Python and expect the portable
folder at `C:\AI\ComfyUI_windows_portable`. If it is elsewhere, set
`COMFYUI_PORTABLE` to the portable folder before running the scripts. For example,
in PowerShell

```powershell
$env:COMFYUI_PORTABLE = 'C:\AI\ComfyUI_windows_portable'
```

The folder must contain `python_embeded\python.exe` and `ComfyUI\`.
The bundled Python needs PyTorch and torchvision from ComfyUI, plus NumPy,
Pillow, SciPy, Transformers, safetensors and einops. Check the bundled environment
and install missing requirements if needed, using its Python. In PowerShell

```powershell
& "$env:COMFYUI_PORTABLE\python_embeded\python.exe" -m pip install -r requirements.txt
```

Set `COMFYUI_PORTABLE` first if using this command. Keep the PyTorch and
torchvision builds compatible with your ComfyUI installation. The requirements
file covers the additional Python packages, not the CUDA installation.

### 2. FLUX models

Place these files under `ComfyUI\models`. Their combined download size is
about 19 GB. Allow additional disk space for generated images and model offloading.

| Folder | Filename | Approximate size | Source |
|---|---|---:|---|
| `diffusion_models` | `flux-2-klein-base-9b-fp8.safetensors` | 9.6 GB | [Black Forest Labs](https://huggingface.co/black-forest-labs/FLUX.2-klein-base-9b-fp8/tree/main) |
| `text_encoders` | `qwen_3_8b_fp8mixed.safetensors` | 8.7 GB | [Comfy Org](https://huggingface.co/Comfy-Org/Flux-2-Klein-9B/tree/main/split_files/text_encoders) |
| `vae` | `flux2-vae.safetensors` | 336 MB | [Comfy Org](https://huggingface.co/Comfy-Org/Flux-2-Klein-9B/tree/main/split_files/vae) |
| `loras` | `manga_colorization.safetensors` | 166 MB | [Manga colorization LoRA](https://huggingface.co/thedeoxen/FLUX.2-klein-9B-manga-colorization-by-reference-LORA/tree/main) |

Sign in to Hugging Face and accept the FLUX license to access the gated model.
The [9B model has a non-commercial license](https://huggingface.co/black-forest-labs/FLUX.2-klein-base-9b-fp8).
The LoRA's license does not override the base model's terms. Review each
model's terms before use.

### 3. Speech bubble detector

Create `detector` beside the scripts. Download `config.json`,
`model.safetensors` and `preprocessor_config.json` from
[the detector model](https://huggingface.co/ogkalu/comic-text-and-bubble-detector/tree/main).
The detector runs locally through PyTorch.

### 4. Input folders

Create `input` beside the scripts and put your JPG, JPEG, PNG or WebP pages
inside. For reference-guided coloring, create `characters` with one colored
picture per character and set `characters = characters` in `config.ini`.
The `output` folder is created automatically.

## Running

Open a terminal in the project folder.

```powershell
.\run.bat --preview
```

Preview requires the bundled Python, detector and its dependencies. The
ComfyUI server need not be running. Red in `output\mask_preview` marks regions
that will be kept from the original.

Start ComfyUI, then run `.\run.bat` or double-click it. The server is expected
at `http://127.0.0.1:8188`. Results go to `output`.

- Existing output pages are skipped. To recolor a page, remove its output and
  change `seed` if desired.
- Masks are saved in `output\masks`. White means keep the original. You can
  edit these PNGs in Paint.
- With `keep_art = yes`, the model's own picture of each page is also saved in
  `output\raw`. `keep_art.py --pages input --colored output\raw` can redo the
  art transfer from it without generating again.
- Existing masks are reused, including in preview. To replace them with fresh
  detections, run `.\run.bat --preview --refresh-masks`. This overwrites
  manual mask edits.
- Use a separate `output_folder` for each story.

## Reference pictures

One colored face per character worked well in our tests. Crop out unrelated
objects because the model may transfer them into the page. A face close-up
shows little of the outfit, so the model has no reference for outfit colors. If
those drift, try a picture per character that also shows the outfit worn in the
story. The model receives each picture as a separate image with no label saying
who it is. It matches pictures to the people on the page from their appearance
alone.

- Set `reference_pages` to a folder of colored pages. A matching filename stem
  uses that page together with any character pictures.
- A page with no matching colored page uses the character pictures. Only when
  there are no character pictures does it get every image in the reference folder.
- Set `reference` to a single fallback picture when both folders are empty.
- With no references, the first colored page is saved as
  `output\reference\reference.png` and reused. Remove that saved reference
  if you want to establish a new one.

## Settings

Edit `config.ini` to set the input and output folders, engine, references and seed.

| Setting | Meaning |
|---|---|
| `theme` | Short lighting and mood instruction |
| `story` | Optional text file used in place of `theme` |
| `page_themes` | Optional text file giving some pages their own theme |
| `keep_art` | Preserve the original drawing structure and dimensions |
| `keep_captions` | Detect and protect lettering over artwork |
| `seed` | Change to try a different coloring |
| `palette_file` | Optional JSON file with a `flux_instruction` string |
| `color_lock` | Optional postprocessing for character colors, off by default |
| `steps` | FLUX sampling steps, 20 by default |
| `cfg` | FLUX guidance strength, 5 by default |
| `character_size` | Side in pixels of each character picture given to FLUX, 384 by default |

Example palette file

```json
{"flux_instruction": "Keep skin tones warm and even across all panels."}
```

### Page themes

`theme` goes to every page, so a scene with different lighting, such as night,
still receives the daytime theme. A page themes file replaces the theme for the
pages it lists. Write one line per scene, the pages, a colon and the theme

```text
# pages: theme
004-006: night, dim street lights, cool blue shadows
007, 009: dusk, orange sky
K-Q: rainy afternoon, gray daylight
```

Pages are file names without the extension. A range covers every page from the
first name to the second in the order the pages are colored, the order shown as
1/N, 2/N and so on. A line without a colon or theme, a name that matches no
page, a page listed twice or a range that runs backwards stops the run before
coloring starts. Keep page themes to
lighting and mood. They are sent to the model unchanged, including with color
lock on.

### FLUX settings

The FLUX path uses Euler at approximately one megapixel, with 20 steps and
CFG 5 unless `steps` and `cfg` say otherwise. These are the values in the
LoRA's example workflow. The base model's general guidance is about 50 steps
and guidance 4, so both are worth comparing on a few pages. Time per page grows
with the number of steps. Character pictures are given to the model at 384
pixels a side unless `character_size` says otherwise. The LoRA's example
workflow gives its single reference at about one megapixel, which for a square
picture is `character_size = 1024`. Larger pictures take longer.

The LoRA trigger is `mngclranm`. With color lock off, the full story text is
sent to the model. Character descriptions can cause colors to spill between
panels. Use a short `theme` if that happens. With color lock on, recognized
character color sentences are used by the postprocessing pass and removed
from the scene prompt.

### Optional color lock

The color lock needs colored character close-ups and additional models. Run
the following with the bundled Python from the project folder

```powershell
$comfy = if ($env:COMFYUI_PORTABLE) { $env:COMFYUI_PORTABLE } else { 'C:\AI\ComfyUI_windows_portable' }
& "$comfy\python_embeded\python.exe" get_lock_models.py
```

This downloads about 1.4 GB of model weights, pinned segmentation source code
and Python packages. Review the upstream licenses before use. Set
`color_lock = yes` to run the pass after coloring. Results go into the
`locked` subfolder with a report. The pass can introduce blotches, so compare
it with the original colorized output before using it.

With `keep_art = yes`, the pass repaints the model's own pictures in
`output\raw`, then puts the original drawing on them once, as coloring does.
Earlier versions repainted the finished pages and then applied the drawing a
second time. That darkened every gray tone again: a tone at 80% brightness came
out at 64%. Pages colored by those versions have no `raw` picture, so the run
names them and leaves them unlocked. Remove their colored pages and run again to
lock them.

Each raw picture also has a JSON record tying it to the source page and normal
colored output. Color lock reuses a raw picture only while all three still match
that record. If the record is missing or stale, remove that page's colored output
and run it again. If a mask is missing, color lock can still restore the original
art, but it cannot protect lettering with that mask.

### Legacy SDXL

`engine = sdxl` uses 25 steps, CFG 6 and Euler ancestral at approximately
1.67 megapixels. It can be faster but colors may drift between pages.
Place [Illustrious-XL-v1.0.safetensors](https://huggingface.co/OnomaAIResearch/Illustrious-XL-v1.0/tree/main)
in `models\checkpoints` and
[Illustrious XL Lineart Anime](https://civitai.com/models/1020431?modelVersionId=1144231)
in `models\controlnet\Illustrious-xl__lineart_anime.safetensors`.
The [file listing](https://civarchive.com/models/1020431?modelVersionId=1144231)
identifies the ControlNet by SHA-256
`dd9f4356c575d548603c5581cf908e94f84c5170eae81eff74a405e278c46d0b`.
Check compatibility with your checkpoint and ComfyUI version. Art preservation
is applied at the original page dimensions when `keep_art = yes`.

## Files

| File | Purpose |
|---|---|
| `run.bat` | Starts the colorizer with ComfyUI's Python |
| `config.ini` | Settings |
| `requirements.txt` | Additional Python dependencies |
| `auto_color.py` | Detection, ComfyUI workflows and batch processing |
| `keep_art.py` | Transfers colors onto original art; also runs with `--pages` and `--colored` |
| `story.py` | Reads story text and extracts recognized character colors |
| `palette_lock.py` | Reads the optional prompt JSON |
| `color_lock.py` | Optional character color matching |
| `get_lock_models.py` | Downloads color-lock dependencies |
| `lock_shim/` | Helpers for the segmentation code |
| `find_faces.py` | Experimental face cropping and grouping, not integrated into the batch pipeline |

## Findings and limitations

Real page tests show that character references help keep hair and outfit colors
close, but the model still changes eye colors and misses details in small panels.
Lighting can drift between scenes. Text prompts that specify clothing can spill
those colors onto other people. Keep the global theme short and focused on mood
and lighting. For page-by-page observations and known untested paths, see
[TEST_NOTES.md](TEST_NOTES.md).

`keep_art` restores the source drawing structure, lettering masks and screentones.
It cannot correct a semantic mistake in the generated colors, such as painting
clothed skin as bare skin. The optional color-lock pass has left blotches in an
earlier test and remains off by default. Black ink stays black. Automatic face
cropping is still experimental.

## Tests

The regression tests use synthetic images and do not require a running ComfyUI
server or model weights. From the project folder, run

```powershell
$comfy = if ($env:COMFYUI_PORTABLE) { $env:COMFYUI_PORTABLE } else { 'C:\AI\ComfyUI_windows_portable' }
& "$comfy\python_embeded\python.exe" -B -m unittest discover -s tests -v
```

## Licensing

No repository-wide code license has been selected. Third-party models and
downloaded code retain their respective licenses. The FLUX 9B model is subject
to its non-commercial terms. Review the linked model cards and upstream
licenses before distributing or using the pipeline.

