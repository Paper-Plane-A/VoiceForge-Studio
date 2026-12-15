# -*- coding: utf-8 -*-
"""Test path helpers shared by unittest and pytest runners."""

import sys
from pathlib import Path

STUDIO_ROOT = Path(__file__).resolve().parent.parent
if str(STUDIO_ROOT) not in sys.path:
    sys.path.insert(0, str(STUDIO_ROOT))
