"""Risk guard: account-level circuit breakers and risk-based position sizing.

Two independent protections (both env-toggleable):

1. Account checks (`check_account`)
   - Daily loss limit: stop opening trades after X% of the day-start balance
     is lost on realized P&L. Resets at UTC midnight.
   - Max drawdown: stop when equity falls X% below its persisted peak
     (peak is stored in the `system_state` table, so it survives restarts).
   - Consecutive losses: stop after N losing trades in a row.

2. Position sizing (`compute_position_size`)
   - Sizes each trade so that the distance to SL risks `RISK_PER_TRADE_PCT`
     of equity, using the broker's tick value/tick size.
   - Rounds down to the symbol's volume step, clamps to broker min/max and
     `RISK_MAX_TRADE_SIZE`, and verifies required margin against free margin.

When disabled, both methods are pass-throughs — existing behavior is unchanged.
"""

import logging
import math
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Optional

from sqlalchemy import func

from config.settings import SETTINGS, Settings
from data.database import get_session
from data.models import SystemState, TradeLog

logger = logging.getLogger(__name__)

_PEAK_EQUITY_PREFIX = "equity_peak:"
_CASH_FLOW_PREFIX = "cash_flow:"


@dataclass(frozen=True)
class RiskDecision:
    """Result of an account-level risk check."""

    allowed: bool
    reason: str = ""
    details: dict = field(default_factory=dict)


def _utcnow_naive() -> datetime:
    """UTC now as a naive datetime (the DB stores tz-naive UTC timestamps)."""
    return datetime.now(timezone.utc).replace(tzinfo=None)


def _get_state(session, key: str) -> Optional[str]:
    row = session.get(SystemState, key)
    return row.value if row else None


def _set_state(session, key: str, value: str) -> None:
    row = session.get(SystemState, key)
    if row is None:
        session.add(SystemState(key=key, value=value))
    else:
        row.value = value
        row.updated_at = _utcnow_naive()


def _floor_to_step(value: float, step: float) -> float:
    """Round DOWN to the nearest multiple of `step` (never up)."""
    if step <= 0:
        return value
    return math.floor((value + 1e-12) / step) * step


class RiskGuard:
    """Account circuit breakers + risk-based position sizing."""

    def __init__(self, settings: Settings = SETTINGS):
        self.settings = settings

    # ── Account-level checks ──────────────────────────────────────────────

    def check_account(self, client) -> RiskDecision:
        """Validate daily loss, drawdown and loss streaks before trading."""
        if not self.settings.risk_guard_enabled:
            return RiskDecision(allowed=True)

        account = client.get_account_info()
        if not account:
            return RiskDecision(False, "no_account_info")

        equity = float(account.get("equity", 0.0))
        balance = float(account.get("balance", 0.0))
        login = account.get("login", 0)

        details = {
            "equity": round(equity, 2),
            "balance": round(balance, 2),
            "currency": account.get("currency", ""),
        }

        # ── Daily realized P&L (account currency) ──
        # Prefer MT5 deal history: TradeLog.final_pnl is price-distance based
        # (quote currency, and ignores contract size), so it is NOT suitable
        # for account-currency loss limits.
        day_start = _utcnow_naive().replace(hour=0, minute=0, second=0, microsecond=0)
        pnl_today = None
        history_getter = getattr(client, "get_realized_pnl_since", None)
        if callable(history_getter):
            try:
                pnl_today = history_getter(day_start)
            except Exception as exc:  # never let history lookup break trading
                logger.warning("Risk guard: MT5 P&L lookup failed: %s", exc)
                pnl_today = None

        if pnl_today is None:
            logger.warning(
                "Risk guard: falling back to trade_log P&L (may not be in "
                "account currency)"
            )
            with get_session() as session:
                pnl_today = (
                    session.query(func.coalesce(func.sum(TradeLog.final_pnl), 0.0))
                    .filter(
                        TradeLog.closed_at >= day_start,
                        TradeLog.final_pnl.isnot(None),
                    )
                    .scalar()
                    or 0.0
                )

        day_start_balance = balance - float(pnl_today)
        daily_loss_pct = (
            max(0.0, -float(pnl_today) / day_start_balance * 100.0)
            if day_start_balance > 0
            else 0.0
        )
        details["pnl_today"] = round(float(pnl_today), 2)
        details["daily_loss_pct"] = round(daily_loss_pct, 2)

        limit = self.settings.risk_daily_loss_limit_pct
        if limit > 0 and daily_loss_pct >= limit:
            logger.warning(
                "Risk guard: daily loss %.2f%% >= limit %.2f%% — blocking new trades",
                daily_loss_pct, limit,
            )
            return RiskDecision(False, "daily_loss_limit", details)

        # ── Consecutive losses (time-limited pause) ──
        max_streak = self.settings.risk_max_consecutive_losses
        if max_streak > 0:
            recent = None
            trades_getter = getattr(client, "get_recent_closed_trades", None)
            if callable(trades_getter):
                try:
                    recent = trades_getter(max_streak)
                except Exception as exc:
                    logger.warning(
                        "Risk guard: MT5 closed-deals lookup failed: %s", exc
                    )
                    recent = None
            if recent is None:
                logger.warning(
                    "Risk guard: falling back to trade_log for the loss streak"
                )
                with get_session() as session:
                    recent = (
                        session.query(TradeLog.final_pnl, TradeLog.closed_at)
                        .filter(
                            TradeLog.closed_at.isnot(None),
                            TradeLog.final_pnl.isnot(None),
                        )
                        .order_by(TradeLog.closed_at.desc(), TradeLog.id.desc())
                        .limit(max_streak)
                        .all()
                    )
            streak = 0
            for pnl, _closed_at in recent:
                if pnl is not None and pnl < 0:
                    streak += 1
                else:
                    break
            details["consecutive_losses"] = streak
            if streak >= max_streak:
                pause_hours = self.settings.risk_streak_pause_hours
                last_loss_at = recent[0][1]
                remaining_h = 0.0
                if pause_hours > 0 and last_loss_at is not None:
                    elapsed_h = (
                        _utcnow_naive() - last_loss_at
                    ).total_seconds() / 3600.0
                    remaining_h = pause_hours - elapsed_h
                    details["streak_pause_remaining_hours"] = round(
                        max(0.0, remaining_h), 2
                    )
                if pause_hours <= 0 or remaining_h > 0:
                    logger.warning(
                        "Risk guard: %d consecutive losses (limit %d) — "
                        "new trades paused for %.1f more hours",
                        streak, max_streak, max(0.0, remaining_h),
                    )
                    return RiskDecision(False, "consecutive_losses", details)

        # ── Peak equity drawdown (cash-flow neutral, persisted) ──
        # Deposits/withdrawals move equity without being trading losses.
        # The stored peak is shifted by the change in net cash flow since the
        # last check, so cash movements neither create nor mask drawdowns.
        net_cash = None
        cash_getter = getattr(client, "get_net_cash_flow", None)
        if callable(cash_getter):
            try:
                net_cash = cash_getter()
            except Exception as exc:
                logger.warning("Risk guard: cash-flow lookup failed: %s", exc)

        peak_key = f"{_PEAK_EQUITY_PREFIX}{login}"
        cf_key = f"{_CASH_FLOW_PREFIX}{login}"
        with get_session() as session:
            stored_peak_raw = _get_state(session, peak_key)
            stored_cf_raw = _get_state(session, cf_key)
            if stored_peak_raw is None or net_cash is None:
                peak = equity
                cf_baseline = net_cash if net_cash is not None else 0.0
            else:
                stored_peak = float(stored_peak_raw)
                stored_cf = float(stored_cf_raw) if stored_cf_raw else 0.0
                peak = stored_peak + (net_cash - stored_cf)
                cf_baseline = net_cash
                if equity > peak:
                    peak = equity
            try:
                _set_state(session, peak_key, f"{peak:.2f}")
                _set_state(session, cf_key, f"{cf_baseline:.2f}")
            except Exception as exc:  # persistence must never block trading
                logger.warning("Risk guard: could not persist peak equity: %s", exc)

        details["net_cash_flow"] = round(net_cash, 2) if net_cash is not None else None
        details["peak_equity"] = round(peak, 2)
        drawdown_pct = (((peak - equity) / peak) * 100.0) if peak > 0 else 0.0
        details["drawdown_pct"] = round(drawdown_pct, 2)

        max_dd = self.settings.risk_max_drawdown_pct
        if max_dd > 0 and drawdown_pct >= max_dd:
            logger.warning(
                "Risk guard: drawdown %.2f%% >= limit %.2f%% — blocking new trades",
                drawdown_pct, max_dd,
            )
            return RiskDecision(False, "max_drawdown", details)

        return RiskDecision(True, "", details)

    # ── Position sizing ───────────────────────────────────────────────────

    def compute_position_size(
        self,
        client,
        symbol: str,
        side: str,
        entry: float,
        stop_loss: float,
        fallback_size: float,
    ) -> tuple[float, str]:
        """Return (lots, note). lots <= 0 means the trade must be skipped."""
        if not self.settings.risk_sizing_enabled:
            return fallback_size, "fixed"

        account = client.get_account_info()
        params = client.get_symbol_trade_params(symbol)
        if not account or not params:
            return fallback_size, "fallback_no_account_or_params"

        distance = abs(float(entry) - float(stop_loss))
        tick_size = float(params.get("tick_size") or 0.0)
        tick_value = float(params.get("tick_value") or 0.0)
        if distance <= 0 or tick_size <= 0 or tick_value <= 0:
            return fallback_size, "fallback_invalid_tick_or_stop"

        equity = float(account.get("equity", 0.0))
        risk_amount = equity * self.settings.risk_per_trade_pct / 100.0
        if risk_amount <= 0:
            return fallback_size, "fallback_no_equity"

        # Loss in account currency for 1.0 lot if SL is hit.
        loss_per_lot = (distance / tick_size) * tick_value

        vol_min = float(params.get("volume_min") or 0.01)
        vol_max = float(params.get("volume_max") or 100.0)
        vol_step = float(params.get("volume_step") or 0.01)

        lots = risk_amount / loss_per_lot
        lots = _floor_to_step(lots, vol_step)

        cap = vol_max
        max_trade_size = self.settings.get_max_trade_size(symbol)
        if max_trade_size > 0:
            cap = min(cap, max_trade_size)
        lots = min(lots, cap)

        if lots < vol_min:
            min_lot_risk = loss_per_lot * vol_min
            if (
                self.settings.risk_block_if_min_lot_exceeds_budget
                and min_lot_risk > risk_amount
            ):
                logger.warning(
                    "Risk sizing: min lot %.4f risks %.2f %s of %.2f budget — skipping %s",
                    vol_min, min_lot_risk, account.get("currency", ""),
                    risk_amount, symbol,
                )
                return 0.0, "risk_budget_below_min_lot"
            logger.warning(
                "Risk sizing: computed %.4f lots below min %.4f — clamping to min "
                "(min-lot risk %.2f exceeds %.2f budget)",
                lots, vol_min, min_lot_risk, risk_amount,
            )
            lots = vol_min

        # ── Margin check ──
        free_margin = float(account.get("free_margin", 0.0))
        margin = client.calc_margin(side, symbol, lots, price=float(entry))
        if margin is not None:
            usable = free_margin * 0.90  # keep a 10% buffer
            if usable <= 0 or margin > usable:
                scale = (usable / margin) if margin > 0 else 0.0
                lots = _floor_to_step(lots * scale, vol_step)
                if lots < vol_min:
                    logger.warning(
                        "Risk sizing: insufficient free margin for %s (need %.2f, "
                        "free %.2f) — skipping",
                        symbol, margin, free_margin,
                    )
                    return 0.0, "insufficient_margin"
                logger.warning(
                    "Risk sizing: reduced %s to %.4f lots to fit free margin "
                    "(margin %.2f, free %.2f)",
                    symbol, lots, margin, free_margin,
                )

        lots = round(lots, 8)
        return lots, "risk_based"
