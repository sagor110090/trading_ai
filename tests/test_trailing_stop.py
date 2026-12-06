"""Tests for the configurable trailing-stop target calculation.

Run from the repo root:
    .venv\\Scripts\\python.exe tests\\test_trailing_stop.py
"""

import os
import sys
import unittest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from trade.position_monitor import compute_trailing_target  # noqa: E402


class TrailingTargetTest(unittest.TestCase):
    def call(self, **overrides):
        params = dict(
            direction="SELL",
            entry=100.0,
            take_profit=90.0,
            current_sl=110.0,
            tp_progress=0.40,
            original_risk=10.0,
            breakeven_progress=0.40,
            step1_progress=0.60,
            step2_progress=0.80,
            step3_progress=0.95,
            breakeven_buffer_r=0.0,
        )
        params.update(overrides)
        return compute_trailing_target(**params)

    def test_below_threshold_no_move(self):
        self.assertIsNone(self.call(tp_progress=0.39))

    def test_sell_breakeven(self):
        self.assertAlmostEqual(self.call(), 100.0)

    def test_sell_breakeven_with_buffer(self):
        # 0.05R of a 10-point risk -> lock 0.5 beyond entry
        self.assertAlmostEqual(self.call(breakeven_buffer_r=0.05), 99.5)

    def test_sell_step_levels(self):
        self.assertAlmostEqual(self.call(tp_progress=0.60), 96.0)  # 40% of TP
        self.assertAlmostEqual(self.call(tp_progress=0.80), 94.0)  # 60% of TP
        self.assertAlmostEqual(self.call(tp_progress=0.95), 92.0)  # 80% of TP

    def test_buy_mirror_levels(self):
        self.assertAlmostEqual(
            self.call(direction="BUY", entry=100.0, take_profit=110.0, current_sl=90.0),
            100.0,
        )
        self.assertAlmostEqual(
            self.call(
                direction="BUY", entry=100.0, take_profit=110.0,
                current_sl=90.0, breakeven_buffer_r=0.05,
            ),
            100.5,
        )

    def test_never_loosens_existing_stop(self):
        # SELL with SL already at 99 is tighter than a 100 target.
        self.assertIsNone(self.call(current_sl=99.0))


if __name__ == "__main__":
    unittest.main(verbosity=2)
