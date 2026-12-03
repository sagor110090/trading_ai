"""Tests for classifying broker closes by realized P&L and cooldown mapping.

Run from the repo root:
    .venv\\Scripts\\python.exe tests\\test_close_classification.py
"""

import os
import sys
import unittest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from trade.position_manager import (  # noqa: E402
    COOLDOWN_AFTER_BREAKEVEN,
    COOLDOWN_AFTER_LOSS,
    COOLDOWN_AFTER_WIN,
    PositionManager,
)
from trade.position_monitor import PositionMonitor  # noqa: E402


class CloseClassificationTest(unittest.TestCase):
    def test_profit_is_win(self):
        reason, _ = PositionMonitor._classify_close_by_pnl(952.0)
        self.assertEqual(reason, "win")

    def test_loss_is_loss(self):
        reason, _ = PositionMonitor._classify_close_by_pnl(-550.0)
        self.assertEqual(reason, "loss")

    def test_zero_is_breakeven(self):
        reason, _ = PositionMonitor._classify_close_by_pnl(0.0)
        self.assertEqual(reason, "breakeven")

    def test_cooldown_mapping_matches_reason(self):
        manager = PositionManager(None)
        self.assertEqual(
            manager._resolve_cooldown_minutes("win"), COOLDOWN_AFTER_WIN
        )
        self.assertEqual(
            manager._resolve_cooldown_minutes("loss"), COOLDOWN_AFTER_LOSS
        )
        self.assertEqual(
            manager._resolve_cooldown_minutes("breakeven"),
            COOLDOWN_AFTER_BREAKEVEN,
        )


if __name__ == "__main__":
    unittest.main(verbosity=2)
