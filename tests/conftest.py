"""Pytest configuration: ensure src is on path for imports."""
import sys
import os

# Add src so "from models.xxx" and "from data.xxx" work (scripts run from project root)
_root = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
_src = os.path.join(_root, "src")
if _src not in sys.path:
    sys.path.insert(0, _src)
