"""Puts the repository root on sys.path so `common` and `mapping` import."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
