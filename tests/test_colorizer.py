import re
import shutil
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
                page_themes_file=None,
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
        graph = auto_color.klein_graph("test", ("page.png", (1024, 1024)),
                                       [("ref.png", (384, 384))], "mngclranm", 42, steps=30, cfg=4.0)
        self.assertEqual(graph["sigmas"]["inputs"]["steps"], 30)
        self.assertEqual(graph["guider"]["inputs"]["cfg"], 4.0)

    def test_color_lock_applies_the_original_art_once(self):
        """A lock that changes nothing must give exactly the page that coloring gave."""
        def unchanged(colored, characters, masks=None, output=None, only=None, **options):
            output = Path(output) if output else Path(colored) / "locked"
            output.mkdir(parents=True, exist_ok=True)
            for picture in Path(colored).iterdir():
                if picture.suffix == ".png" and (only is None or picture.stem in only):
                    shutil.copy(picture, output / picture.name)

        for engine in ("sdxl", "flux"):
            with self.subTest(engine=engine), tempfile.TemporaryDirectory() as directory:
                root = Path(directory)
                (root / "input").mkdir()
                (root / "comfy" / "input").mkdir(parents=True)
                for folder, name in auto_color.KLEIN_FILES.items():
                    (root / "comfy" / "models" / folder).mkdir(parents=True)
                    (root / "comfy" / "models" / folder / name).touch()
                gray_page(80, 120).save(root / "input" / "001.png")
                generated = root / "generated.png"
                Image.new("RGB", (96, 144), (220, 120, 80)).save(generated)
                face = root / "alex.png"
                Image.new("RGB", (32, 32), "white").save(face)
                args = SimpleNamespace(
                    color_lock=True, preview=False, refresh_masks=False,
                    folder=root / "input", output=root / "output", engine=engine,
                    reference=None, reference_pages=[], characters=[face], captions=True,
                    keep_art=True, theme="", base_prompt="test", negative="test", seed=1,
                    page_themes_file=None, lock={}, story_text="",
                    palette=None, steps=20, cfg=5.0, character_size=384,
                )
                with patch.object(auto_color, "COMFY", root / "comfy"), \
                     patch.object(auto_color, "read_settings", return_value=args), \
                     patch.object(auto_color.urllib.request, "urlopen"), \
                     patch.object(auto_color, "detect_bubbles", return_value=np.zeros((120, 80), bool)), \
                     patch.object(auto_color, "run", return_value=generated), \
                     patch.object(auto_color.color_lock, "missing_files", return_value=[]), \
                     patch.object(auto_color.color_lock, "free_comfy"), \
                     patch.object(auto_color.color_lock, "lock_folder", side_effect=unchanged) as lock:
                    auto_color.main()
                self.assertEqual(Path(lock.call_args[0][0]), root / "output" / "raw")
                colored = np.asarray(Image.open(root / "output" / "001.png"))
                locked = np.asarray(Image.open(root / "output" / "locked" / "001.png"))
                np.testing.assert_array_equal(locked, colored)

    def test_unmatched_page_keeps_character_pictures(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "comfy" / "input").mkdir(parents=True)
            generated = root / "generated.png"
            Image.new("RGB", (64, 96), (220, 120, 80)).save(generated)
            pages = []
            for name in ("010", "011"):
                pages.append(root / (name + ".png"))
                Image.new("RGB", (100, 140), "blue").save(pages[-1])
            face = root / "alex.png"
            Image.new("RGB", (50, 50), "red").save(face)

            def references(page_key, characters):
                args = SimpleNamespace(reference_pages=pages, characters=characters, theme="", palette=None,
                                       seed=1, keep_art=True, steps=20, cfg=5.0, character_size=384)
                with patch.object(auto_color, "COMFY", root / "comfy"), \
                     patch.object(auto_color, "run", return_value=generated) as run:
                    auto_color.color_with_klein(args, "test", gray_page(80, 120), np.zeros((120, 80), bool),
                                                None, page_key=page_key)
                graph = run.call_args[0][0]
                return [graph[key + "_size"]["inputs"]["width"] for key in sorted(graph)
                        if re.fullmatch(r"colors\d+", key)]

            self.assertEqual(references("001", [face]), [384])           # no matching page: the character
            self.assertEqual(len(references("010", [face])), 2)          # matching page and the character
            self.assertEqual(len(references("001", [])), 2)              # no characters: the colored pages

    def test_character_size_setting(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "comfy" / "input").mkdir(parents=True)
            generated = root / "generated.png"
            Image.new("RGB", (64, 96), (220, 120, 80)).save(generated)
            face = root / "alex.png"
            Image.new("RGB", (50, 50), "red").save(face)
            args = SimpleNamespace(reference_pages=[], characters=[face], theme="", palette=None,
                                   seed=1, keep_art=True, steps=20, cfg=5.0, character_size=512)
            with patch.object(auto_color, "COMFY", root / "comfy"), \
                 patch.object(auto_color, "run", return_value=generated) as run:
                auto_color.color_with_klein(args, "test", gray_page(80, 120), np.zeros((120, 80), bool), None)
            self.assertEqual(run.call_args[0][0]["colors0_size"]["inputs"]["width"], 512)

    def test_page_themes_file(self):
        names = ["001", "002", "003", "004", "K", "L", "M", "ch1-005"]
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "page_themes.txt"
            path.write_text("# comment\n\n002-003: night, dim street lights\nk–l, ch1-005: dusk: orange sky\n",
                            encoding="utf-8")
            self.assertEqual(story.page_themes(path, names), {
                "002": "night, dim street lights", "003": "night, dim street lights",
                "K": "dusk: orange sky", "L": "dusk: orange sky", "ch1-005": "dusk: orange sky"})
            for wrong in ("009: night", "003-002: night", "002: night\n002-003: day", "002 night", "002:"):
                path.write_text(wrong, encoding="utf-8")
                with self.assertRaises(ValueError):
                    story.page_themes(path, names)

    def test_page_themes_reach_the_prompt(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "input").mkdir()
            (root / "comfy" / "input").mkdir(parents=True)
            for name in ("001", "002"):
                Image.new("RGB", (80, 120), "white").save(root / "input" / (name + ".png"))
            themes = root / "page_themes.txt"
            themes.write_text("002: night, cool moonlight\n", encoding="utf-8")
            generated = root / "generated.png"
            Image.new("RGB", (96, 144), (100, 150, 200)).save(generated)
            args = SimpleNamespace(
                color_lock=False, preview=False, refresh_masks=False,
                folder=root / "input", output=root / "output", engine="sdxl",
                reference=None, reference_pages=[], characters=[], captions=True,
                keep_art=True, theme="warm indoor light", base_prompt="test", negative="test", seed=1,
                page_themes_file=themes,
            )
            with patch.object(auto_color, "COMFY", root / "comfy"), \
                 patch.object(auto_color, "read_settings", return_value=args), \
                 patch.object(auto_color.urllib.request, "urlopen"), \
                 patch.object(auto_color, "detect_bubbles", return_value=np.zeros((120, 80), bool)), \
                 patch.object(auto_color, "run", return_value=generated) as run:
                auto_color.main()
            prompts = [call[0][0]["pos"]["inputs"]["text"] for call in run.call_args_list]
            self.assertEqual(prompts, ["test, warm indoor light", "test, night, cool moonlight"])

    def test_settings(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "input").mkdir()
            config = root / "config.ini"

            def read(lines):
                config.write_text("[settings]\ninput_folder = %s\n%s\n" % (root / "input", lines), encoding="utf-8")
                with patch.object(sys, "argv", ["auto_color.py", "--config", str(config)]):
                    return auto_color.read_settings()

            args = read("")
            self.assertEqual((args.engine, args.steps, args.cfg, args.character_size), ("flux", 20, 5.0, 384))
            self.assertIsNone(args.page_themes_file)
            (root / "themes.txt").write_text("001: night\n", encoding="utf-8")
            args = read("steps = 30\ncfg = 4\ncharacter_size = 768\npage_themes = %s" % (root / "themes.txt"))
            self.assertEqual((args.steps, args.cfg, args.character_size), (30, 4.0, 768))
            self.assertEqual(args.page_themes_file, root / "themes.txt")
            for wrong in ("steps = 0", "steps = many", "cfg = 0.5", "character_size = 32",
                          "page_themes = %s" % (root / "missing.txt")):
                with self.assertRaises(SystemExit):
                    read(wrong)

    def test_keep_art_command_finds_masks_beside_raw_folder(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            for folder in ("input", "output/raw", "output/masks"):
                (root / folder).mkdir(parents=True)
            Image.new("RGB", (40, 60), (200, 200, 200)).save(root / "input" / "001.png")
            Image.new("RGB", (40, 60), (220, 120, 80)).save(root / "output" / "raw" / "001.png")
            mask = np.zeros((60, 40), np.uint8)
            mask[10:20, 10:20] = 255
            Image.fromarray(mask).save(root / "output" / "masks" / "001.png")
            argv = ["keep_art.py", "--pages", str(root / "input"), "--colored", str(root / "output" / "raw")]
            with patch.object(sys, "argv", argv):
                keep_art.main()
            result = Image.open(root / "output" / "raw" / "art_kept" / "001.png")
            self.assertEqual(result.getpixel((15, 15)), (200, 200, 200))    # masked: the original
            self.assertNotEqual(result.getpixel((30, 40)), (200, 200, 200))  # elsewhere: colored


def gray_page(width, height):
    """Paper with a light and a mid gray tone, where applying the drawing twice would show."""
    page = np.full((height, width), 250, np.uint8)
    page[:, width // 3:] = 200
    page[:, 2 * width // 3:] = 160
    return Image.fromarray(page).convert("RGB")


if __name__ == "__main__":
    unittest.main()
