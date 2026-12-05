"""Pytest configuration: ensures the project root is on sys.path and
PROJECT_ROOT is set, so `src.*` imports and config loading work the same
way whether tests are run locally, in Docker, or on CI, without requiring
callers to export PROJECT_ROOT manually.
"""

import os
import sys
from pathlib import Path

_ROOT = Path(__file__).resolve().parent
os.environ.setdefault("PROJECT_ROOT", str(_ROOT))
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))
