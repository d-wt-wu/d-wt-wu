import sys
import unittest
import xml.etree.ElementTree as ET
from datetime import date
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))
import build_readme as b


def commit(message, when, kind="User"):
    return {
        "commit": {"message": message, "author": {"date": when}},
        "author": {"type": kind},
        "html_url": "https://example.com/c",
    }


class BuildReadme(unittest.TestCase):
    def test_replace_block_keeps_surrounding_text(self):
        text = "a\n<!-- x starts -->\nold\n<!-- x ends -->\nz"
        self.assertEqual(b.replace_block(text, "x", r"new \1"), "a\n<!-- x starts -->\nnew \\1\n<!-- x ends -->\nz")

    def test_missing_block_is_an_error(self):
        with self.assertRaises(ValueError):
            b.replace_block("nothing here", "x", "new")

    def test_unfinished_month_is_left_out(self):
        rows = [
            {"report_date": "2026-10-31", "reported_records": 5},
            {"report_date": "2026-11-01", "reported_records": 2},
            {"report_date": "2026-11-29", "reported_records": 3},
        ]
        self.assertEqual(b.monthly_totals(rows, date(2026, 11, 29)), [("2026-10", 5)])
        self.assertEqual(b.monthly_totals(rows, date(2026, 11, 30)), [("2026-10", 5), ("2026-11", 5)])

    def test_commits_skip_merges_and_bots_and_sort_newest_first(self):
        out = b.render_commits(
            {
                "one": [commit("Merge pull request #1", "2026-12-20T00:00:00Z"), commit("Old [skip ci]", "2026-11-05T00:00:00Z")],
                "two": [commit("New\n\nbody", "2026-12-18T12:00:00Z"), commit("Bot", "2026-12-19T00:00:00Z", "Bot")],
            }
        )
        self.assertNotIn("Merge", out)
        self.assertNotIn("Bot", out)
        self.assertNotIn("skip ci", out)
        self.assertLess(out.index("New"), out.index("Old"))
        self.assertIn("two, Dec 18, 2026", out)

    def test_evening_commits_use_the_toronto_date(self):
        self.assertEqual(b.toronto_date("2026-12-19T02:06:32Z"), date(2026, 12, 18))

    def test_commit_titles_cannot_break_the_table(self):
        self.assertIn(r"\<td\>", b.render_commits({"r": [commit("<td> x", "2026-12-18T00:00:00Z")]}))

    def test_chart_is_valid_svg_in_both_themes(self):
        months = [("2026-10", 5422), ("2026-11", 4840)]
        for theme in b.THEMES:
            root = ET.fromstring(b.render_chart(months, theme))
            self.assertIn("4,840", "".join(root.itertext()))

    def test_one_source_down_keeps_old_values(self):
        readme = b.ROOT / "README.md"
        before = readme.read_text(encoding="utf-8")
        try:
            with mock.patch.object(b, "update_commute", side_effect=OSError("asleep"), __name__="update_commute"), \
                 mock.patch.object(b, "update_commits", side_effect=lambda text: text, __name__="update_commits"):
                self.assertEqual(b.main(), 0)
            self.assertEqual(readme.read_text(encoding="utf-8"), before)
        finally:
            readme.write_text(before, encoding="utf-8")


if __name__ == "__main__":
    unittest.main()
