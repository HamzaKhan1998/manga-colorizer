"""Read the character and wardrobe instructions used by the colorizer."""
import json
from pathlib import Path


def read_palette(path):
    data = json.loads(Path(path).read_text(encoding='utf-8-sig'))
    if not isinstance(data.get('flux_instruction'), str):
        raise ValueError('palette.json needs a flux_instruction string')
    return data
