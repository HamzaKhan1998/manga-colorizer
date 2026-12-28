# Code review notes

The `fix/color-consistency` changes address three observed pipeline issues: character references were dropped for pages without a matching full-page reference, global lighting prompts could be wrong for individual scenes, and color lock could apply the source drawing twice.

This update also adds safeguards around those flows:

- Color lock accepts only raw model output whose SHA-256 record still matches the source page and ordinary colored output. If either has changed, or the record is missing, that page is skipped with a warning instead of reusing a possibly stale generation.
- A missing mask no longer aborts locked-output recomposition. The original art is still transferred, but speech bubbles and lettering cannot receive exact mask protection without that mask.
- FLUX `cfg` must be finite; values such as `nan` and `inf` are rejected.

The repository tests mock ComfyUI and color-lock calls. They check control flow and prompt construction, not whether real model output looks better. The color-lock option remains experimental and off by default. A visual comparison on representative pages is still needed after the next available generation run.
