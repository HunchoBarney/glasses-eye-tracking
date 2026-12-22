"""The guide every agent loads must stay short enough to load and must not send readers to missing files."""
import re
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
GUIDES = ("AGENTS.md", "docs/history.md")
# Agent tools stop reading AGENTS.md at 32,000 characters without saying so.
# Ten kilobytes also keeps it short enough for people to read in full.
AGENTS_LIMIT_BYTES = 10_000


class GuideTests(unittest.TestCase):
    def test_agent_rules_stay_short_enough_to_load(self):
        self.assertLess((ROOT / "AGENTS.md").stat().st_size, AGENTS_LIMIT_BYTES)

    def test_links_point_to_files_that_exist(self):
        for guide in GUIDES:
            path = ROOT / guide
            for target in re.findall(r"\]\((?!https?://)([^)#]+)\)", path.read_text(encoding="utf-8")):
                with self.subTest(guide=guide, target=target):
                    self.assertTrue((path.parent / target).exists())


if __name__ == "__main__":
    unittest.main()
