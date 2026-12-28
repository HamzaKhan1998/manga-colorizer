"""The one story description that applies to every page, and the character colors written in it.

Write it in ordinary sentences. When a sentence names a character (a file name in the characters
folder, such as "teacher") and gives a color for their hair or clothes, the color lock uses it.
"""
import re

COLORS = {
    "black": (38, 34, 36), "white": (238, 236, 232), "grey": (135, 135, 138), "gray": (135, 135, 138),
    "silver": (190, 192, 198), "brown": (112, 76, 54), "chestnut": (132, 72, 46), "blonde": (226, 192, 118),
    "golden": (212, 170, 80), "gold": (212, 170, 80), "red": (188, 42, 46), "wine red": (122, 32, 50),
    "crimson": (160, 26, 50), "maroon": (110, 32, 40), "burgundy": (112, 28, 46), "pink": (228, 140, 160),
    "orange": (222, 124, 50), "yellow": (230, 198, 72), "green": (70, 128, 76), "olive": (114, 114, 62),
    "teal": (42, 122, 124), "blue": (56, 96, 172), "navy blue": (36, 46, 86), "navy": (36, 46, 86),
    "sky blue": (136, 188, 228), "purple": (112, 72, 148), "violet": (126, 86, 168), "beige": (214, 194, 164),
    "cream": (238, 227, 200), "tan": (192, 158, 120), "charcoal": (62, 64, 70),
}
SHADES = ("dark", "deep", "light", "pale", "bright")

# the word in the story -> the body part the segmentation model labels
ITEMS = {"hair": "hair", "eyes": "eyes"}
for part, words in {
        "topwear": "jacket shirt top coat cardigan sweater blouse kimono vest hoodie uniform robe",
        "bottomwear": "skirt pants trousers jeans shorts",
        "headwear": "headband hat cap bandana helmet",
        "neckwear": "scarf tie necktie necklace",
        "footwear": "shoes boots sandals"}.items():
    ITEMS.update({word: part for word in words.split()})
ITEMS["dress"] = "dress"

_COLOR = (r"(?:(?P<%s_shade>" + "|".join(SHADES) + r")[ -])?(?P<%s>" +
          "|".join(sorted(COLORS, key=len, reverse=True)) + r")(?![a-z])")
_ITEM = r"(?P<%s>" + "|".join(ITEMS) + r")\b"
_JOINERS = "and|with|over|under|on|her|his|their|a|an|the"
# "dark blue silk jacket": up to three describing words may sit between the color and the thing
_BEFORE = re.compile(r"\b" + _COLOR % ("c1", "c1") +
                     r"(?:[ -](?!(?:" + _JOINERS + r")\b)[a-z]+(?:-[a-z]+)?){0,3}?[ -]" + _ITEM % "i1")
# "hair is dark brown"
_AFTER = re.compile(r"\b" + _ITEM % "i2" + r"\s+(?:is|are)\s+(?:a\s+)?" + _COLOR % ("c2", "c2"))


def read_story(path):
    """The text of the story file without its comment lines (those starting with #)."""
    if not path or not path.is_file():
        return ""
    lines = path.read_text(encoding="utf-8-sig").splitlines()
    return "\n".join(line for line in lines if not line.lstrip().startswith("#")).strip()


def page_themes(path, names):
    """Read a page themes file: {page name: theme} for each page it lists.

    names are the page names (file names without extension) in the order they are colored.
    Each line is "pages: theme". pages is a page name, a range such as 004-006, or several of those
    separated by commas; a range covers every page from the first name to the second in coloring
    order. The theme replaces the global theme for those pages. Lines starting with # are comments.
    Raises ValueError, naming the line, for anything it cannot match.
    """
    order = {name.casefold(): index for index, name in enumerate(names)}
    themes = {}
    for number, line in enumerate(path.read_text(encoding="utf-8-sig").splitlines(), 1):
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        pages, colon, theme = line.partition(":")  # page names cannot hold a colon, themes can
        if not colon or not theme.strip():
            raise ValueError("line %d: write it as 'pages: theme'" % number)
        for part in pages.split(","):
            for index in _pages_in(part.strip(), order, number):
                if names[index] in themes:
                    raise ValueError("line %d: page %s already has a theme" % (number, names[index]))
                themes[names[index]] = theme.strip()
    return themes


def _pages_in(part, order, number):
    """The positions of the pages that one page name or range covers."""
    if part.casefold() in order:
        return [order[part.casefold()]]
    # a range: split at a dash where both sides are page names (names may hold dashes themselves)
    found = set()
    for cut, character in enumerate(part):
        first, last = part[:cut].strip().casefold(), part[cut + 1:].strip().casefold()
        if character in "-\u2013" and first in order and last in order:
            found.add((order[first], order[last]))
    if len(found) > 1:
        raise ValueError("line %d: %s can be read as more than one range" % (number, part))
    if not found:
        raise ValueError("line %d: no page named %s" % (number, part or "(blank)"))
    start, end = found.pop()
    if start > end:
        raise ValueError("line %d: %s runs backwards" % (number, part))
    return range(start, end + 1)


def sentences(text):
    return [s.strip() for s in re.split(r"(?<=[.!?;])\s+|\n+", text) if s.strip()]


def _shade(rgb, word):
    if word in ("dark", "deep"):
        return tuple(round(v * 0.65) for v in rgb)
    if word in ("light", "pale"):
        return tuple(round(v + (255 - v) * 0.35) for v in rgb)
    if word == "bright":
        mean = sum(rgb) / 3
        return tuple(min(max(round(mean + (v - mean) * 1.25), 0), 255) for v in rgb)
    return rgb


def _read(text, names):
    """Return ({character: {part: rgb}}, the sentences that gave no character a color)."""
    spoken = {name.replace("_", " ").lower(): name for name in names}
    who = None
    if spoken:
        who = re.compile(r"\b(" + "|".join(re.escape(n) for n in sorted(spoken, key=len, reverse=True)) + r")\b")
    colors, dresses, others = {}, {}, []
    subject = None
    for sentence in sentences(text):
        lower = sentence.lower()
        mentions = [(m.start(), spoken[m.group(1)]) for m in who.finditer(lower)] if who else []
        # "She wears..." carries on about whoever the last sentence named
        if not mentions and not re.match(r"(he|she|they|his|her|their)\b", lower):
            subject = None
        found = [(m.start(), m.group("i1"), m.group("c1"), m.group("c1_shade")) for m in _BEFORE.finditer(lower)]
        found += [(m.start(), m.group("i2"), m.group("c2"), m.group("c2_shade")) for m in _AFTER.finditer(lower)]
        used = False
        for position, item, color, shade in sorted(found, key=lambda f: f[0]):
            before = [name for start, name in mentions if start <= position]
            name = before[-1] if before else (mentions[0][1] if mentions else subject)
            if name is None:
                continue
            used = True
            rgb = _shade(COLORS[color], shade)
            if ITEMS[item] == "dress":
                dresses[name] = rgb
            else:
                # the first one named wins: "a navy jacket over a white shirt" is a navy top
                colors.setdefault(name, {}).setdefault(ITEMS[item], rgb)
        if mentions:
            subject = mentions[-1][1]
        if not used:
            others.append(sentence)
    # a dress colors the skirt, and the top too unless something is worn over it
    for name, rgb in dresses.items():
        parts = colors.setdefault(name, {})
        parts.setdefault("bottomwear", rgb)
        parts.setdefault("topwear", rgb)
    return colors, others


def character_colors(text, names):
    return _read(text, names)[0]


def scene_text(text, names):
    """The story without the sentences that set a character's colors.

    Clothing colors in the prompt tend to spill onto other characters, so when the color lock is on
    it applies those, and the colorizer only gets the rest.
    """
    return " ".join(_read(text, names)[1])
