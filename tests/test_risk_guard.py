"""Unit tests for the risk guard (circuit breakers + risk-based sizing).

Run from the repo root:
    .venv\\Scripts\\python.exe tests\\test_risk_guard.py

Uses a temporary SQLite database (env is set before importing the app
modules, so this never touches the live trading_ai.db).
"""

import os
import sys
import tempfile
import unittest
from dataclasses import replace
from datetime import datetime, timedelta, timezone

# ── Isolate from the live database BEFORE importing app modules ──
_TMP_DIR = tempfile.mkdtemp(prefix="trading_ai_risk_test_")
os.environ["USE_SQLITE"] = "true"
os.environ["SQLITE_DB_PATH"] = os.path.join(_TMP_DIR, "risk_test.db")
os.environ["RISK_GUARD_ENABLED"] = "true"
os.environ["RISK_DAILY_LOSS_LIMIT_PCT"] = "3.0"
os.environ["RISK_MAX_DRAWDOWN_PCT"] = "8.0"
os.environ["RISK_MAX_CONSECUTIVE_LOSSES"] = "3"
os.environ["RISK_SIZING_ENABLED"] = "true"
os.environ["RISK_PER_TRADE_PCT"] = "0.5"
os.environ["RISK_MAX_TRADE_SIZE"] = "1.0"
os.environ["RISK_BLOCK_IF_MIN_LOT_EXCEEDS_BUDGET"] = "false"

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from config.settings import SETTINGS  # noqa: E402
from data.database import create_tables, get_session  # noqa: E402
from data.models import SystemState, TradeLog  # noqa: E402
from trade.risk_guard import RiskGuard  # noqa: E402


def _utcnow() -> datetime:
    return datetime.now(timezone.utc).replace(tzinfo=None)


class FakeClient:
    """Minimal stand-in for MT5Client used by the risk guard."""

    def __init__(
        self,
        equity: float = 10000.0,
        balance: float = 10000.0,
        free_margin: float = 9000.0,
        login: int = 111,
        margin_per_lot: float = 100.0,
        realized_pnl: float = None,
        recent_closed: list = None,
        net_cash_flow: float = 0.0,
    ) -> None:
        self.equity = equity
        self.balance = balance
        self.free_margin = free_margin
        self.login = login
        self.margin_per_lot = margin_per_lot
        # None = MT5 history unavailable -> guard falls back to trade_log
        self.realized_pnl = realized_pnl
        self.recent_closed = recent_closed
        self.net_cash_flow = net_cash_flow

    def get_realized_pnl_since(self, since_utc):
        return self.realized_pnl

    def get_recent_closed_trades(self, limit: int = 20):
        if self.recent_closed is None:
            return None
        return self.recent_closed[:limit]

    def get_net_cash_flow(self):
        return self.net_cash_flow

    def get_account_info(self):
        return {
            "balance": self.balance,
            "equity": self.equity,
            "margin": 0.0,
            "free_margin": self.free_margin,
            "profit": 0.0,
            "currency": "USD",
            "login": self.login,
        }

    def get_symbol_trade_params(self, symbol: str):
        # BTC-like: tick 0.01, tick value 0.01 per lot -> 1 lot loses
        # distance/tick_size*tick_value = distance * 1.0 in quote currency.
        return {
            "broker_symbol": symbol,
            "tick_size": 0.01,
            "tick_value": 0.01,
            "point": 0.01,
            "volume_min": 0.01,
            "volume_max": 100.0,
            "volume_step": 0.01,
            "bid": 60000.0,
            "ask": 60000.0,
        }

    def calc_margin(self, side, symbol, volume, price=None):
        return volume * self.margin_per_lot


def _guarded(**overrides):
    """Settings with only the guard/sizing knobs overridden."""
    base = {
        "risk_guard_enabled": True,
        "risk_daily_loss_limit_pct": 3.0,
        "risk_max_drawdown_pct": 8.0,
        "risk_max_consecutive_losses": 3,
        "risk_streak_pause_hours": 6.0,
        "risk_sizing_enabled": True,
        "risk_per_trade_pct": 1.0,
        "risk_max_trade_size": 1.0,
        "risk_block_if_min_lot_exceeds_budget": False,
    }
    base.update(overrides)
    return replace(SETTINGS, **base)


class RiskGuardTestBase(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        create_tables()

    def setUp(self):
        with get_session() as session:
            session.query(TradeLog).delete()
            session.query(SystemState).delete()

    def _add_trade(self, pnl: float, closed_at: datetime = None) -> None:
        closed_at = closed_at or _utcnow()
        with get_session() as session:
            session.add(
                TradeLog(
                    symbol="BTCUSD",
                    direction="SELL",
                    size=0.01,
                    entry_price=60000.0,
                    exit_price=59900.0,
                    stop_loss=60500.0,
                    take_profit=59500.0,
                    opened_at=closed_at - timedelta(hours=1),
                    closed_at=closed_at,
                    final_pnl=pnl,
                    close_reason="sl_hit",
                    source="system",
                )
            )


class AccountChecksTest(RiskGuardTestBase):
    def test_disabled_guard_allows_everything(self):
        guard = RiskGuard(_guarded(risk_guard_enabled=False))
        self._add_trade(-500.0)
        self.assertTrue(guard.check_account(FakeClient(equity=9000.0)).allowed)

    def test_daily_loss_limit_blocks(self):
        guard = RiskGuard(
            _guarded(
                risk_daily_loss_limit_pct=3.0,
                risk_max_drawdown_pct=0,
                risk_max_consecutive_losses=0,
            )
        )
        decision = guard.check_account(
            FakeClient(equity=9600.0, balance=9600.0, realized_pnl=-400.0)
        )  # 4% of the 10000 day-start balance
        self.assertFalse(decision.allowed)
        self.assertEqual(decision.reason, "daily_loss_limit")
        self.assertAlmostEqual(decision.details["daily_loss_pct"], 4.0, places=1)

    def test_daily_loss_falls_back_to_trade_log(self):
        guard = RiskGuard(
            _guarded(
                risk_daily_loss_limit_pct=3.0,
                risk_max_drawdown_pct=0,
                risk_max_consecutive_losses=0,
            )
        )
        self._add_trade(-400.0)  # fallback source when MT5 history is unavailable
        decision = guard.check_account(FakeClient(equity=9600.0, balance=9600.0))
        self.assertFalse(decision.allowed)
        self.assertEqual(decision.reason, "daily_loss_limit")

    def test_mt5_history_takes_precedence_over_trade_log(self):
        guard = RiskGuard(
            _guarded(
                risk_daily_loss_limit_pct=3.0,
                risk_max_drawdown_pct=0,
                risk_max_consecutive_losses=0,
            )
        )
        self._add_trade(-400.0)  # stale, price-based row that must be ignored
        decision = guard.check_account(
            FakeClient(equity=9990.0, balance=9990.0, realized_pnl=-10.0)
        )
        self.assertTrue(decision.allowed)

    def test_daily_loss_within_limit_allows(self):
        guard = RiskGuard(
            _guarded(
                risk_daily_loss_limit_pct=3.0,
                risk_max_drawdown_pct=0,
                risk_max_consecutive_losses=0,
            )
        )
        decision = guard.check_account(
            FakeClient(equity=9800.0, balance=9800.0, realized_pnl=-200.0)
        )  # 2% of the 10000 day-start balance
        self.assertTrue(decision.allowed)

    def test_max_drawdown_blocks(self):
        guard = RiskGuard(
            _guarded(
                risk_daily_loss_limit_pct=0,
                risk_max_drawdown_pct=8.0,
                risk_max_consecutive_losses=0,
            )
        )
        # First call establishes the equity peak at 10000.
        self.assertTrue(guard.check_account(FakeClient(equity=10000.0)).allowed)
        # Now equity drops 10% below the peak.
        decision = guard.check_account(FakeClient(equity=9000.0))
        self.assertFalse(decision.allowed)
        self.assertEqual(decision.reason, "max_drawdown")
        self.assertAlmostEqual(decision.details["drawdown_pct"], 10.0, places=1)

    def test_withdrawal_is_not_counted_as_drawdown(self):
        guard = RiskGuard(
            _guarded(
                risk_daily_loss_limit_pct=0,
                risk_max_drawdown_pct=8.0,
                risk_max_consecutive_losses=0,
            )
        )
        # Establish the peak on trading equity (no cash flow).
        self.assertTrue(
            guard.check_account(
                FakeClient(equity=10000.0, balance=10000.0, net_cash_flow=0.0)
            ).allowed
        )
        # Withdraw 2000: equity drops to 8000, but the peak is shifted down by
        # the same amount -> no drawdown, trading allowed.
        decision = guard.check_account(
            FakeClient(equity=8000.0, balance=8000.0, net_cash_flow=-2000.0)
        )
        self.assertTrue(decision.allowed)
        self.assertAlmostEqual(decision.details["peak_equity"], 8000.0, places=2)
        self.assertAlmostEqual(decision.details["drawdown_pct"], 0.0, places=2)

    def test_consecutive_losses_block(self):
        guard = RiskGuard(
            _guarded(
                risk_daily_loss_limit_pct=0,
                risk_max_drawdown_pct=0,
                risk_max_consecutive_losses=3,
            )
        )
        now = _utcnow()
        recent = [
            (-30.0, now - timedelta(hours=1)),
            (-20.0, now - timedelta(hours=2)),
            (-10.0, now - timedelta(hours=3)),
        ]
        decision = guard.check_account(FakeClient(recent_closed=recent))
        self.assertFalse(decision.allowed)
        self.assertEqual(decision.reason, "consecutive_losses")
        self.assertGreater(decision.details["streak_pause_remaining_hours"], 0)

    def test_old_loss_streak_allows_after_pause(self):
        guard = RiskGuard(
            _guarded(
                risk_daily_loss_limit_pct=0,
                risk_max_drawdown_pct=0,
                risk_max_consecutive_losses=3,
                risk_streak_pause_hours=6.0,
            )
        )
        now = _utcnow()
        recent = [
            (-30.0, now - timedelta(hours=8)),
            (-20.0, now - timedelta(hours=9)),
            (-10.0, now - timedelta(hours=10)),
        ]
        decision = guard.check_account(FakeClient(recent_closed=recent))
        self.assertTrue(decision.allowed)

    def test_win_breaks_loss_streak(self):
        guard = RiskGuard(
            _guarded(
                risk_daily_loss_limit_pct=0,
                risk_max_drawdown_pct=0,
                risk_max_consecutive_losses=3,
            )
        )
        now = _utcnow()
        recent = [
            (50.0, now - timedelta(hours=1)),
            (-20.0, now - timedelta(hours=2)),
            (-10.0, now - timedelta(hours=3)),
        ]
        decision = guard.check_account(FakeClient(recent_closed=recent))
        self.assertTrue(decision.allowed)


class PositionSizingTest(RiskGuardTestBase):
    def test_risk_based_size(self):
        guard = RiskGuard(_guarded(risk_per_trade_pct=1.0))
        # equity 10000 -> risk 100; SL distance 500 -> loss/lot 500 -> 0.2 lots
        size, note = guard.compute_position_size(
            FakeClient(), "BTCUSD", "SELL", 60000.0, 59500.0, fallback_size=0.01
        )
        self.assertEqual(note, "risk_based")
        self.assertAlmostEqual(size, 0.20, places=4)

    def test_size_rounds_down_to_step(self):
        guard = RiskGuard(_guarded(risk_per_trade_pct=1.0))
        # distance 333 -> loss/lot 333 -> raw 0.3003 -> floor to 0.30
        size, note = guard.compute_position_size(
            FakeClient(), "BTCUSD", "SELL", 60000.0, 59667.0, fallback_size=0.01
        )
        self.assertEqual(note, "risk_based")
        self.assertAlmostEqual(size, 0.30, places=4)

    def test_caps_at_max_trade_size(self):
        guard = RiskGuard(_guarded(risk_per_trade_pct=1.0, risk_max_trade_size=0.10))
        size, note = guard.compute_position_size(
            FakeClient(), "BTCUSD", "SELL", 60000.0, 59500.0, fallback_size=0.01
        )
        self.assertEqual(note, "risk_based")
        self.assertAlmostEqual(size, 0.10, places=4)

    def test_clamps_to_min_lot(self):
        guard = RiskGuard(_guarded(risk_per_trade_pct=0.001))
        size, note = guard.compute_position_size(
            FakeClient(), "BTCUSD", "SELL", 60000.0, 59500.0, fallback_size=0.01
        )
        self.assertEqual(note, "risk_based")
        self.assertAlmostEqual(size, 0.01, places=4)

    def test_blocks_when_min_lot_exceeds_budget(self):
        guard = RiskGuard(
            _guarded(
                risk_per_trade_pct=0.001,
                risk_block_if_min_lot_exceeds_budget=True,
            )
        )
        size, note = guard.compute_position_size(
            FakeClient(), "BTCUSD", "SELL", 60000.0, 59500.0, fallback_size=0.01
        )
        self.assertLessEqual(size, 0.0)
        self.assertEqual(note, "risk_budget_below_min_lot")

    def test_reduces_size_for_free_margin(self):
        guard = RiskGuard(_guarded(risk_per_trade_pct=1.0))
        # 0.2 lots would need 120 margin; free=100 -> usable=90 -> 0.15 lots
        size, note = guard.compute_position_size(
            FakeClient(free_margin=100.0, margin_per_lot=600.0),
            "BTCUSD", "SELL", 60000.0, 59500.0, fallback_size=0.01,
        )
        self.assertEqual(note, "risk_based")
        self.assertAlmostEqual(size, 0.15, places=4)

    def test_sizing_disabled_returns_fallback(self):
        guard = RiskGuard(_guarded(risk_sizing_enabled=False))
        size, note = guard.compute_position_size(
            FakeClient(), "BTCUSD", "SELL", 60000.0, 59500.0, fallback_size=0.02
        )
        self.assertEqual(note, "fixed")
        self.assertEqual(size, 0.02)


if __name__ == "__main__":
    unittest.main(verbosity=2)
