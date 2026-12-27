import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
from PIL import Image, ImageDraw

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import auto_color
import keep_art
import story


class ColorizerTests(unittest.TestCase):
    def test_keep_art_preserves_dimensions_ink_and_mask(self):
        page = Image.new("RGB", (80, 120), "white")
        ImageDraw.Draw(page).line((10, 10, 30, 30), fill="black", width=3)
        mask = np.zeros((120, 80), dtype=bool)
        mask[70:80, 20:30] = True
        result = keep_art.keep_art(page, Image.new("RGB", (32, 48), "red"), mask)
        self.assertEqual(result.size, page.size)
        self.assertEqual(result.getpixel((10, 10)), (0, 0, 0))
        self.assertEqual(result.getpixel((22, 72)), (255, 255, 255))

    def test_sdxl_honors_keep_art(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "input").mkdir()
            (root / "comfy" / "input").mkdir(parents=True)
            Image.new("RGB", (80, 120), "white").save(root / "input" / "001.png")
            generated = root / "generated.png"
            Image.new("RGB", (96, 144), (100, 150, 200)).save(generated)
            args = SimpleNamespace(
                color_lock=False, preview=False, refresh_masks=False,
                folder=root / "input", output=root / "output", engine="sdxl",
                reference=None, reference_pages=[], characters=[], captions=True,
                keep_art=True, theme="", base_prompt="test", negative="test", seed=1,
            )
            with patch.object(auto_color, "COMFY", root / "comfy"), \
                 patch.object(auto_color, "read_settings", return_value=args), \
                 patch.object(auto_color.urllib.request, "urlopen"), \
                 patch.object(auto_color, "detect_bubbles", return_value=np.zeros((120, 80), bool)), \
                 patch.object(auto_color, "run", return_value=generated):
                auto_color.main()
            with Image.open(root / "output" / "001.png") as result:
                self.assertEqual(result.size, (80, 120))

    def test_preview_reuses_or_refreshes_masks(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "input").mkdir()
            Image.new("RGB", (20, 30), "white").save(root / "input" / "001.png")
            args = SimpleNamespace(
                color_lock=False, preview=True, refresh_masks=False,
                folder=root / "input", output=root / "output", engine="flux",
                captions=True, reference=None,
            )
            mask = np.zeros((30, 20), bool)
            with patch.object(auto_color, "read_settings", return_value=args), \
                 patch.object(auto_color, "detect_bubbles", return_value=mask) as detect:
                auto_color.main()
                auto_color.main()
                self.assertEqual(detect.call_count, 1)
                args.refresh_masks = True
                auto_color.main()
                self.assertEqual(detect.call_count, 2)

    def test_story_colors_and_flux_graph(self):
        colors = story.character_colors("Alex has dark brown hair. She wears a blue jacket.", ["Alex"])
        self.assertIn("hair", colors["Alex"])
        self.assertIn("topwear", colors["Alex"])
        graph = auto_color.klein_graph("test", ("page.png", (1024, 1024)),
                                       [("ref.png", (384, 384))], "mngclranm", 42)
        self.assertEqual(graph["sigmas"]["inputs"]["steps"], 20)
        self.assertEqual(graph["guider"]["inputs"]["cfg"], 5.0)
        self.assertEqual(graph["lora"]["inputs"]["strength_model"], 1.0)


if __name__ == "__main__":
    unittest.main()
