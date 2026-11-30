"""Tests for using the broker's actual fill price in OrderResult.

Run from the repo root:
    .venv\\Scripts\\python.exe tests\\test_executor_entry_price.py
"""

import os
import sys
import unittest
from types import SimpleNamespace

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import trade.executor as executor  # noqa: E402
from config.settings import SignalType  # noqa: E402


class FakeClient:
    def get_positions(self):
        return []

    def get_latest_price(self, symbol):
        return {"bid": 58873.00, "ask": 58873.50}


def make_signal():
    # SELL: entry below SL, TP below entry (signal distances preserved).
    return SimpleNamespace(
        symbol="BTCUSD",
        signal=SignalType.SELL,
        entry=58873.00,
        stop_loss=59103.33,
        take_profit=58529.10,
    )


class FillPriceTest(unittest.TestCase):
    def setUp(self):
        self._orig = executor.mt5_place_order

    def tearDown(self):
        executor.mt5_place_order = self._orig

    def test_entry_level_is_broker_fill_not_stop_level(self):
        def fake_place_order(**kwargs):
            return 12345, 58873.64

        executor.mt5_place_order = fake_place_order
        result = executor.mt5_place_trade(FakeClient(), make_signal(), size=0.01)

        self.assertTrue(result.success)
        self.assertEqual(result.deal_reference, "12345")
        self.assertAlmostEqual(result.entry_level, 58873.64, places=2)
        # SL/TP are the adjusted levels (entry + 0.8/1.2 ATR distances),
        # never equal to the entry.
        self.assertAlmostEqual(result.stop_level, 59103.00, delta=0.5)
        self.assertAlmostEqual(result.profit_level, 58529.50, delta=0.5)
        self.assertNotEqual(result.entry_level, result.stop_level)


if __name__ == "__main__":
    unittest.main(verbosity=2)
