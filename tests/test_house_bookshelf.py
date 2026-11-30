from contextlib import chdir
import importlib.util
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch
from xml.etree import ElementTree as ET

WORLD = Path(__file__).resolve().parents[1] / "sim/world.py"
SPEC = importlib.util.spec_from_file_location("house_world", WORLD)
world = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(world)


class BookshelfHouseTests(unittest.TestCase):
    def test_generation_replaces_only_the_screen_and_preserves_other_models(self):
        def item(name, center, half):
            return {"name": name, "center": center, "half": half, "color": [.4, .3, .2, 1]}

        geometry = [
            item("workshop_shelf", [22.75, 11.55, .18], [.7, .28, .035]),
            item("workshop_book", [22.28, 11.55, .42], [.065, .18, .2]),
            item("workshop_search_screen", [21.35, 10.15, 1.15], [.1, .8, 1.15]),
            item("red_marker", [22.65, 9.9, 1.6], [.2, .2, .2]),
        ]
        with TemporaryDirectory() as scratch:
            root = Path(scratch)
            source = root / "upstream-house.json"
            source.write_text(json.dumps({"world": {"geometry": geometry}}))
            for name in ("x500_base", "x500"):
                model = root / name / "model.sdf"
                model.parent.mkdir()
                model.write_text('<sdf><model name="x500"><pose/><link name="base_link"/></model></sdf>')
            with chdir(root), patch.multiple(world, HOUSE_RECORDING=source, MODELS=root):
                original_topics = world.write_world("house")
                original = ET.parse("world.sdf").find("world")
                variant_topics = world.write_world(world.BOOKSHELF_HOUSE)
                variant = ET.parse("world.sdf").find("world")

        self.assertEqual(original.get("name"), "agv")
        self.assertEqual(variant.get("name"), "house_bookshelf")
        self.assertIn("/agv/contact/workshop_search_screen_2", original_topics)
        self.assertNotIn("/agv/contact/workshop_search_screen_2", variant_topics)
        self.assertIsNone(variant.find("model[@name='workshop_search_screen_2']"))
        for name in ("red_marker_3", "workshop_shelf_0", "workshop_book_1", "agv_x500"):
            self.assertEqual(ET.tostring(original.find(f"model[@name='{name}']")).strip(),
                             ET.tostring(variant.find(f"model[@name='{name}']")).strip())
        shelf = variant.find("model[@name='doorway_bookshelf_shelf_4']")
        self.assertEqual(shelf.findtext("link/collision/geometry/box/size"), "0.56 1.4 0.07")
        self.assertIn("/agv/contact/doorway_bookshelf_shelf_4", variant_topics)
        back = variant.find("model[@name='doorway_bookshelf_back_2']")
        self.assertGreater(float(back.findtext("pose").split()[0]), float(shelf.findtext("pose").split()[0]))
