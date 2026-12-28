# Real-page test notes

Updated 2026-12-28 from the hand-reviewed restaurant-chapter runs and the
separate Naruto 221 raw test. These are observations from particular pages and
seeds, not guarantees for other inputs.

## Restaurant chapter

The untouched batch and the hand-picked best-pages folder differ on pages 4–6.
The best-pages folder includes manual substitutions from extra generations:

- Page 4 uses the top panel from seed 41.
- Page 5 uses a full page from seed 1234.
- Page 6 uses a small middle panel from seed 41.

In the untouched run, the woman's dress turns gray on page 4 and purple on page
6. On page 5, part of her clothed back is colored like bare skin. Other recurring
misses include a navy dress where wine red was intended, a teal skirt and
bracelet in a small kitchen panel, and drinks colored green.

Hair and outfit colors hold best in larger, well-referenced panels. The chef's
hair shifts between brown and gray. Eye colors vary between red, brown, gray and
green, sometimes within a page. Small figures and panels lose clothing detail.
Night scenes can look like daylight. A cream cardigan can be mistaken for the
red dress. Page 1 title and caption lettering was speckled. Colorized shading
and detail still fell short of the supplied ChatGPT-colored pages.

One close-up per character worked better than a combined character sheet or
panel-by-panel generation. Clothing colors in a global story prompt spilled
onto other characters, so keep the global theme focused on lighting and mood.
The page-specific prompts and references are an attempt to address these misses,
but they have not yet been shown to eliminate manual corrections.

## Separate Naruto 221 raw test

The recorded test used no character names or descriptions. The model's original
repaints are in the raw output folder, with a separate `art_kept` result. The
raw generation can change drawn content. `keep_art` helps restore lines,
screentones and lettering, but cannot repair a wrong semantic color, such as
clothed skin colored as bare skin. A close-up containing a prop also caused the
prop's color or shape to appear elsewhere.

The color-lock pass left blotches on faces in an earlier test. Keep
`color_lock = no` unless a later comparison shows a clear improvement. Color
locking also uses one color per selected body part, which cannot represent
layered clothing reliably, and it does not fix incorrect scene lighting.

## Reference and scene tests

Colored page references are configured for selected ranges, but the notes do not
record a completed run proving that they improve results. Keep the reference
pages and character close-ups consistent. Each attached reference increases
runtime.

Scene-specific prompts can describe a local outfit or setting, but long detailed
instructions can still lead to color spill, redraws or wrong details. The
scene-prompt generator and fixed reference map need review against actual
outputs before treating them as reliable.

## K–Q status

Pages K–Q were staged for a separate test. On 2026-12-28, the local ComfyUI
endpoint at `127.0.0.1:8188` did not respond, so generation did not start and
there are no K–Q results to evaluate yet.

## Practical reruns

- Existing output pages are skipped. Remove only the page you want to regenerate.
- Save the seed and reference set alongside any hand-picked result.
- Compare the untouched output with manually assembled pages so the two are not
  mistaken for one automatic run.
- Evaluate `keep_art` and color lock separately. They address different problems.

## Implementation review follow-up

The color-consistency branch adds page-specific lighting themes, preserves character references when no matching full-page reference exists, and runs color lock against raw model outputs so the original page art is restored only once. Color lock now verifies each raw image against its source page and ordinary colored output before reuse; stale or unverifiable raw images are skipped. A missing mask no longer crashes locked-output recomposition, though exact lettering protection is unavailable for that page. Non-finite FLUX `cfg` values are rejected.

The repository tests mock generation and color-lock calls. They check pipeline wiring and prompt construction, not visual quality with a live ComfyUI model. A visual comparison on representative pages is still needed when generation is available.
