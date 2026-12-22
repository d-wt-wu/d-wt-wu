import sys
import unittest
import xml.etree.ElementTree as ET
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))
import card


def attempt(text, p=0.5):
    return [[c, p] for c in text]


RUN = {
    "params": 1000, "steps": 100, "curve": [4.0, 3.0, 2.0, 1.5],
    "stages": [
        {"step": 0, "seconds": 0, "loss": 4.0, "tries": [attempt("const <&>\n\n  x")]},
        {"step": 100, "seconds": 65, "loss": 1.5, "tries": [attempt("prose only here"), attempt("const a = f(b);\n  if (a) {\n    g(a);\n  }")]},
    ],
}


class Card(unittest.TestCase):
    def test_card_is_valid_svg_and_escapes_code(self):
        text = "".join(ET.fromstring(card.build(RUN, "me-gpt")).itertext())
        self.assertIn("me-gpt", text)
        self.assertIn("<&>", text)
        self.assertIn("1:05", text)

    def test_last_stage_prefers_code_over_prose(self):
        self.assertNotIn("prose", "".join(ET.fromstring(card.build(RUN, "x")).itertext()))

    def test_blank_lines_and_long_lines_are_trimmed(self):
        lines = card.to_lines(attempt("a\n\n   \n" + "b" * 200))
        self.assertEqual([len(line) for line in lines], [1, card.COLUMNS])

    def test_shades_follow_confidence(self):
        self.assertEqual([card.shade(p) for p in (0.01, 0.2, 0.5, 0.8, 0.99)], [0, 1, 2, 3, 4])


if __name__ == "__main__":
    unittest.main()
