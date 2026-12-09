from __future__ import annotations

import unittest

from src.classes import ANIME_CLASSES, NUM_CLASSES, get_class_label, get_display_name


class TestAnimeClasses(unittest.TestCase):
    def test_num_classes_matches_checkpoint(self) -> None:
        self.assertEqual(NUM_CLASSES, 231)
        self.assertEqual(len(ANIME_CLASSES), 231)

    def test_index_stability_spot_checks(self) -> None:
        self.assertEqual(ANIME_CLASSES[0], "A Lull in the Sea")
        self.assertEqual(ANIME_CLASSES[10], "Attack on Titan")
        self.assertEqual(ANIME_CLASSES[230], "xxxHOLiC Kei")

    def test_display_name_normalization(self) -> None:
        self.assertEqual(get_display_name("FateZero"), "Fate/Zero")
        self.assertEqual(get_display_name("Steins Gate"), "Steins;Gate")
        self.assertEqual(get_display_name("cowboy bebop"), "Cowboy Bebop")
        self.assertEqual(get_display_name("Carpcaptor Sakura"), "Cardcaptor Sakura")
        self.assertEqual(
            get_display_name("Nausica\ufffd of the Valley of the Wind"),
            "Nausicaä of the Valley of the Wind",
        )
        self.assertEqual(get_display_name("Death Note"), "Death Note")

    def test_get_class_label_bounds(self) -> None:
        self.assertEqual(get_class_label(45), "Fate/Zero")
        self.assertEqual(get_class_label(45, clean=False), "FateZero")
        with self.assertRaises(IndexError):
            get_class_label(-1)
        with self.assertRaises(IndexError):
            get_class_label(NUM_CLASSES)


if __name__ == "__main__":
    unittest.main()
