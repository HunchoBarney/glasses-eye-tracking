"""Import this first in a test of a tool, and the test can import the tools by name."""
import sys
from pathlib import Path

TOOLS = Path(__file__).resolve().parents[2] / "tools"
for folder in (TOOLS / "pupil_bench", TOOLS / "eye_recording", TOOLS / "screen_bend", TOOLS):
    sys.path.insert(0, str(folder))
