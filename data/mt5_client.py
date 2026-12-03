"""MetaTrader 5 (MT5) client for candle data and trading."""

import logging
import time
from datetime import datetime, timedelta, timezone
from typing import Optional

import pandas as pd

from config.settings import SETTINGS, Symbol, Timeframe
from config.utils import normalize_symbol

logger = logging.getLogger(__name__)

# MT5 timeframe constants must come from the MetaTrader5 module itself.
# Minute frames happen to match their minute count, but hourly/daily frames do not.
_TIMEFRAME_MAP: dict[Timeframe, str] = {
    Timeframe.M1: "TIMEFRAME_M1",
    Timeframe.M5: "TIMEFRAME_M5",
    Timeframe.M15: "TIMEFRAME_M15",
    Timeframe.H1: "TIMEFRAME_H1",
    Timeframe.H4: "TIMEFRAME_H4",
    Timeframe.D1: "TIMEFRAME_D1",
}

# MT5 symbol names (may differ from Capital.com)
_SYMBOL_MAP: dict[Symbol, str] = {
    Symbol.XAUUSD: "XAUUSD",
    Symbol.BTCUSD: "BTCUSD",
    Symbol.ETHUSD: "ETHUSD",
    Symbol.EURUSD: "EURUSD",
}

# Suffixes tried when the base symbol name isn't found. "m" first because
# some brokers (e.g. Exness) use it as the standard suffix (BTCUSDm, XAGUSDm).
_SYMBOL_SUFFIXES: tuple[str, ...] = ("m", ".i", ".raw", ".pro", ".ecn", ".micro", ".mini")


class MT5Client:
    """MetaTrader 5 client for market data and trading."""

    def __init__(self) -> None:
        self._connected = False
        self._mt5 = None

    def connect(self, max_retries: int = 3) -> bool:
        """Connect to MT5 terminal using credentials from SETTINGS.

        Args:
            max_retries: Maximum number of connection attempts with exponential backoff.

        Note: MT5 terminal must be installed on your computer.
        """
        for attempt in range(1, max_retries + 1):
            try:
                import MetaTrader5 as mt5
                self._mt5 = mt5

                # Get credentials from settings
                mt5_cfg = SETTINGS.mt5

                if attempt == 1:
                    logger.info("Attempting MT5 connection...")
                    logger.info("  Login: %s", mt5_cfg.login if mt5_cfg.login else "N/A")
                    logger.info("  Server: %s", mt5_cfg.server if mt5_cfg.server else "N/A")
                    logger.info("  Timeout: %d ms", mt5_cfg.timeout)

                # Try to initialize with login if credentials provided
                if mt5_cfg.login and mt5_cfg.server:
                    password = mt5_cfg.password if mt5_cfg.password else ""

                    if not mt5.initialize(
                        login=mt5_cfg.login,
                        password=password,
                        server=mt5_cfg.server,
                        timeout=mt5_cfg.timeout // 1000,  # Convert ms to seconds
                    ):
                        error_code = mt5.last_error()
                        logger.warning(
                            "Attempt %d/%d: MT5 initialize() failed, error code = %s",
                            attempt, max_retries, error_code
                        )
                        if attempt < max_retries:
                            # Exponential backoff: 2s, 4s, 8s
                            wait_time = 2 ** attempt
                            logger.info("Retrying in %d seconds...", wait_time)
                            time.sleep(wait_time)
                            continue
                        else:
                            logger.error("MT5 connection failed after %d attempts", max_retries)
                            logger.error("Possible issues:")
                            logger.error("  1. MT5 terminal not installed")
                            logger.error("  2. Incorrect login, password, or server name")
                            logger.error("  3. Server name format (check with your broker)")
                            logger.error("  4. Account is disabled or blocked")
                            return False

                    # Verify login was successful
                    account_info = mt5.account_info()
                    if account_info is None:
                        logger.warning("Attempt %d/%d: MT5 initialized but no account info", attempt, max_retries)
                        if attempt < max_retries:
                            wait_time = 2 ** attempt
                            time.sleep(wait_time)
                            continue
                        else:
                            logger.error("MT5 login failed after %d attempts - no account info", max_retries)
                            mt5.shutdown()
                            return False

                    logger.info("MT5 initialized successfully: %s@%s", mt5_cfg.login, mt5_cfg.server)
                    logger.info("  Account: %s", account_info.login)
                    logger.info("  Server: %s", account_info.server)
                    logger.info("  Balance: %s", account_info.balance)
                else:
                    # Try without login (terminal must be running and logged in)
                    if not mt5.initialize():
                        error_code = mt5.last_error()
                        logger.warning(
                            "Attempt %d/%d: MT5 initialize() failed, error code = %s",
                            attempt, max_retries, error_code
                        )
                        if attempt < max_retries:
                            wait_time = 2 ** attempt
                            logger.info("Retrying in %d seconds...", wait_time)
                            time.sleep(wait_time)
                            continue
                        else:
                            logger.error("MT5 terminal connection failed after %d attempts", max_retries)
                            logger.error("MT5 terminal must be running and logged in")
                            return False
                    logger.info("MT5 initialized via terminal")

                # Wait for the terminal to actually load its symbol database.
                # On a cold boot, account_info() can succeed before symbols_get()
                # returns anything, after which every symbol lookup fails with
                # "Available symbols: []". This is the real readiness signal.
                # Non-fatal: if it still isn't ready, fetch_candles() will
                # force a reconnect and retry on each cycle.
                self._wait_for_symbols(timeout=30.0)

                self._connected = True
                logger.info("Connected to MetaTrader 5")
                return True

            except ImportError:
                logger.error("MetaTrader5 library not installed. Install with: pip install MetaTrader5")
                return False
            except Exception as e:
                logger.warning("Attempt %d/%d: Exception during MT5 connection: %s", attempt, max_retries, e)
                if attempt < max_retries:
                    wait_time = 2 ** attempt
                    logger.info("Retrying in %d seconds...", wait_time)
                    time.sleep(wait_time)
                else:
                    logger.error("Failed to connect to MT5 after %d attempts: %s", max_retries, e)
                    return False

        return False

    def _ensure_connected(self) -> None:
        if not self._connected:
            if not self.connect():
                raise ConnectionError("Cannot connect to MetaTrader 5")

    def _wait_for_symbols(self, timeout: float = 30.0, poll: float = 2.0) -> int:
        """Poll until MT5 exposes its symbol database.

        `mt5.initialize()` + `account_info()` can succeed before the
        terminal has finished loading the server's symbol list, after which
        `symbols_get()` returns an empty tuple and every symbol lookup fails
        with "Available symbols: []". This polls until at least one symbol
        appears (or the timeout elapses). Returns the symbol count seen.
        """
        deadline = time.time() + timeout
        count = 0
        while time.time() < deadline:
            symbols = self._mt5.symbols_get()
            count = len(symbols) if symbols else 0
            if count > 0:
                logger.info("MT5 symbol database ready: %d symbols", count)
                return count
            logger.info("Waiting for MT5 symbol database to load...")
            time.sleep(poll)
        logger.warning(
            "MT5 symbol database still empty after %.0fs — terminal may not be fully connected",
            timeout,
        )
        return count

    def _resolve_symbol(self, mt5_symbol: str):
        """Find symbol_info for mt5_symbol, trying common broker suffixes and
        a fuzzy match against the available symbol list.

        Returns (symbol_info, resolved_name, attempted_names).
        """
        attempted = [mt5_symbol]
        symbol_info = self._mt5.symbol_info(mt5_symbol)
        if not symbol_info:
            for suffix in _SYMBOL_SUFFIXES:
                alt_symbol = f"{mt5_symbol}{suffix}"
                info = self._mt5.symbol_info(alt_symbol)
                if info:
                    logger.info("Symbol '%s' found as '%s' in MT5", mt5_symbol, alt_symbol)
                    symbol_info = info
                    mt5_symbol = alt_symbol
                    break
                attempted.append(alt_symbol)

        if not symbol_info:
            available = self._get_available_symbols()
            for avail in (available or []):
                a = avail.replace(".", "")
                b = mt5_symbol.replace(".", "")
                if b in a or a in b:
                    info = self._mt5.symbol_info(avail)
                    if info:
                        logger.info("Symbol '%s' matched to '%s' in MT5", mt5_symbol, avail)
                        symbol_info = info
                        mt5_symbol = avail
                        break

        return symbol_info, mt5_symbol, attempted

    def fetch_candles(
        self,
        symbol: Symbol,
        timeframe: Timeframe,
        limit: int = 500,
        from_date: Optional[datetime] = None,
        to_date: Optional[datetime] = None,
    ) -> pd.DataFrame:
        """Fetch candle data from MT5.

        Args:
            symbol: Trading symbol.
            timeframe: Candle timeframe.
            limit: Max candles to fetch (MT5 max is ~100000 depending on timeframe).
            from_date: Optional start datetime.
            to_date: Optional end datetime.

        Returns DataFrame with columns: timestamp, open, high, low, close, volume, spread.
        """
        self._ensure_connected()

        mt5_symbol = _SYMBOL_MAP.get(symbol, symbol.value)
        mt5_tf_name = _TIMEFRAME_MAP.get(timeframe)
        if not mt5_tf_name:
            raise ValueError(f"No timeframe mapping for {timeframe}")
        mt5_tf = getattr(self._mt5, mt5_tf_name, None)
        if mt5_tf is None:
            raise ValueError(f"MT5 module missing timeframe constant {mt5_tf_name}")

        # Resolve the MT5 symbol (broker may use suffixes like BTCUSDm).
        symbol_info, mt5_symbol, attempted = self._resolve_symbol(mt5_symbol)

        # If nothing resolved AND the broker's symbol list is empty, the
        # terminal most likely hasn't finished loading its symbol database
        # (common on cold boot) or the connection dropped mid-session.
        # _ensure_connected() only connects once, so force a fresh connect
        # and retry once — this is what lets the loop self-heal each cycle
        # instead of failing BTCUSD for the whole session.
        if not symbol_info and not self._get_available_symbols():
            logger.warning(
                "MT5 symbol database empty — forcing reconnect before retrying '%s'",
                mt5_symbol,
            )
            self._connected = False
            try:
                if self.connect():
                    symbol_info, mt5_symbol, attempted = self._resolve_symbol(mt5_symbol)
            except Exception as e:
                logger.error("Reconnect attempt failed: %s", e)

        if not symbol_info:
            available = self._get_available_symbols()
            logger.error("Symbol '%s' not found in MT5 (tried: %s). Available symbols: %s",
                        mt5_symbol, ", ".join(set(attempted)), available[:20] if available else "[]")
            return pd.DataFrame()
        if not symbol_info.visible and not self._mt5.symbol_select(mt5_symbol, True):
            logger.error("Failed to select MT5 symbol '%s' in Market Watch", mt5_symbol)
            return pd.DataFrame()

        # Fetch rates
        if from_date and to_date:
            # Fetch range
            rates = self._mt5.copy_rates_range(mt5_symbol, mt5_tf, from_date, to_date)
        elif from_date:
            # Fetch from date to now
            rates = self._mt5.copy_rates_from(mt5_symbol, mt5_tf, from_date, limit)
        else:
            # Fetch last N candles
            rates = self._mt5.copy_rates_from_pos(mt5_symbol, mt5_tf, 0, limit)

        if rates is None or len(rates) == 0:
            logger.warning(
                "No candle data returned for %s %s (mt5 timeframe=%s, last_error=%s)",
                symbol.value,
                timeframe.value,
                mt5_tf,
                self._mt5.last_error(),
            )
            return pd.DataFrame()

        df = pd.DataFrame(rates)

        # MT5 returns time as Unix timestamp in seconds
        df["timestamp"] = pd.to_datetime(df["time"], unit="s", utc=True)

        # Rename MT5 columns to match our schema
        df = df.rename(columns={
            "open": "open",
            "high": "high",
            "low": "low",
            "close": "close",
            "tick_volume": "volume",
        })

        # MT5 doesn't provide spread in historical data, calculate from bid/ask if needed
        df["spread"] = 0.0

        # Select and order columns
        df = df[["timestamp", "open", "high", "low", "close", "volume", "spread"]]

        # Drop rows with zero prices
        df = df[(df["open"] > 0) & (df["high"] > 0) & (df["low"] > 0) & (df["close"] > 0)]

        logger.info("Fetched %d candles for %s %s", len(df), symbol.value, timeframe.value)
        return df

    def get_latest_price(self, symbol) -> Optional[dict]:
        """Get the latest bid/ask for a symbol.

        Args:
            symbol: Symbol enum or string (e.g., "BTCUSD")

        Returns dict with bid, ask, spread, timestamp.
        """
        self._ensure_connected()

        # Handle both Symbol enum and string
        if hasattr(symbol, "value"):
            symbol_str = symbol.value
        else:
            symbol_str = str(symbol)

        mt5_symbol = _SYMBOL_MAP.get(Symbol(symbol_str) if symbol_str in [s.value for s in Symbol] else symbol_str, symbol_str)
        tick = self._mt5.symbol_info_tick(mt5_symbol)

        if tick is None:
            # Try common broker suffixes (try "m" first for brokers using it as standard)
            for suffix in ["m", ".i", ".raw", ".pro", ".ecn", ".micro", ".mini"]:
                alt_symbol = f"{mt5_symbol}{suffix}"
                alt_tick = self._mt5.symbol_info_tick(alt_symbol)
                if alt_tick:
                    tick = alt_tick
                    mt5_symbol = alt_symbol
                    break

        if tick is None:
            # Try fuzzy match against available symbols
            available = self._get_available_symbols()
            for avail in (available or []):
                if mt5_symbol.replace(".", "") in avail.replace(".", "") or avail.replace(".", "") in mt5_symbol.replace(".", ""):
                    alt_tick = self._mt5.symbol_info_tick(avail)
                    if alt_tick:
                        tick = alt_tick
                        mt5_symbol = avail
                        logger.info("get_latest_price: symbol '%s' matched to '%s'", symbol_str, avail)
                        break

        if tick is None:
            logger.error("Failed to get tick for %s (tried: %s)", mt5_symbol, symbol_str)
            return None

        return {
            "bid": float(tick.bid),
            "ask": float(tick.ask),
            "spread": float(tick.ask - tick.bid),
            "timestamp": datetime.now(tz=timezone.utc),
        }

    def get_account_info(self) -> Optional[dict]:
        """Get account information."""
        self._ensure_connected()
        info = self._mt5.account_info()
        if info is None:
            return None
        return {
            "balance": float(info.balance),
            "equity": float(info.equity),
            "margin": float(info.margin),
            "free_margin": float(info.margin_free),
            "profit": float(info.profit),
            "currency": str(info.currency),
            "login": int(info.login),
        }

    def _resolve_broker_symbol(self, symbol: str):
        """Resolve a logical symbol to the broker's symbol (suffix-aware).

        Returns (broker_symbol, symbol_info) or (None, None).
        """
        self._ensure_connected()
        mt5 = self._mt5
        info = mt5.symbol_info(symbol)
        if info is not None:
            return symbol, info
        for suffix in ("m", ".i", ".raw", ".pro", ".ecn", ".micro", ".mini"):
            alt = f"{symbol}{suffix}"
            info = mt5.symbol_info(alt)
            if info is not None:
                return alt, info
        return None, None

    def get_symbol_trade_params(self, symbol: str) -> Optional[dict]:
        """Return the symbol parameters needed for risk sizing/margin checks."""
        broker_symbol, info = self._resolve_broker_symbol(symbol)
        if info is None:
            return None
        mt5 = self._mt5
        tick = mt5.symbol_info_tick(broker_symbol)
        if tick is None:
            mt5.symbol_select(broker_symbol, True)
            tick = mt5.symbol_info_tick(broker_symbol)
        return {
            "broker_symbol": broker_symbol,
            "tick_size": float(info.trade_tick_size or info.point or 0.0),
            "tick_value": float(info.trade_tick_value or 0.0),
            "point": float(info.point or 0.0),
            "volume_min": float(info.volume_min or 0.01),
            "volume_max": float(info.volume_max or 100.0),
            "volume_step": float(info.volume_step or 0.01),
            "bid": float(tick.bid) if tick is not None else None,
            "ask": float(tick.ask) if tick is not None else None,
        }

    def calc_margin(
        self, side: str, symbol: str, volume: float, price: Optional[float] = None
    ) -> Optional[float]:
        """Estimate margin required for an order, in account currency."""
        broker_symbol, info = self._resolve_broker_symbol(symbol)
        if info is None:
            return None
        mt5 = self._mt5
        if price is None:
            tick = mt5.symbol_info_tick(broker_symbol)
            if tick is None:
                return None
            price = tick.ask if side.upper() == "BUY" else tick.bid
        order_type = (
            mt5.ORDER_TYPE_BUY if side.upper() == "BUY" else mt5.ORDER_TYPE_SELL
        )
        margin = mt5.order_calc_margin(order_type, broker_symbol, float(volume), float(price))
        return float(margin) if margin is not None else None

    def get_realized_pnl_since(self, since_utc: datetime) -> Optional[float]:
        """Sum realized P&L (profit+swap+commission+fee) since a UTC time.

        Values come from MT5 deal history and are in the ACCOUNT currency
        (e.g. BDT) — this is the authoritative source for the daily-loss
        circuit breaker. Returns None if history is unavailable.
        """
        self._ensure_connected()
        mt5 = self._mt5
        from_ts = int(
            since_utc.replace(tzinfo=timezone.utc).timestamp()
            if since_utc.tzinfo is None
            else since_utc.timestamp()
        )
        to_ts = int(datetime.now(timezone.utc).timestamp()) + 60
        deals = mt5.history_deals_get(from_ts, to_ts)
        if deals is None:
            return None
        total = 0.0
        for deal in deals:
            if deal.type not in (mt5.DEAL_TYPE_BUY, mt5.DEAL_TYPE_SELL):
                continue  # skip balance/credit operations
            total += (
                float(deal.profit)
                + float(deal.swap)
                + float(deal.commission)
                + float(getattr(deal, "fee", 0.0) or 0.0)
            )
        return total

    def get_net_cash_flow(self) -> Optional[float]:
        """Sum deposits/withdrawals (balance operations) in ACCOUNT currency.

        Used to make the drawdown breaker cash-flow neutral: a withdrawal must
        not look like a trading loss. Returns None if history is unavailable.
        """
        self._ensure_connected()
        mt5 = self._mt5
        now = datetime.now(timezone.utc)
        from_ts = int((now - timedelta(days=3650)).timestamp())
        to_ts = int(now.timestamp()) + 60
        deals = mt5.history_deals_get(from_ts, to_ts)
        if deals is None:
            return None
        total = 0.0
        for deal in deals:
            if deal.type == mt5.DEAL_TYPE_BALANCE:
                total += float(deal.profit)
        return total

    def get_recent_closed_trades(
        self, limit: int = 20, lookback_days: int = 60
    ) -> Optional[list[tuple[float, datetime]]]:
        """Return the most recent closing deals as (pnl, closed_at_utc).

        P&L values are in the ACCOUNT currency (MT5 deal history). Used by
        the consecutive-loss circuit breaker — TradeLog P&L is price-based
        and not reliable for this. Returns None if history is unavailable.
        """
        self._ensure_connected()
        mt5 = self._mt5
        now = datetime.now(timezone.utc)
        from_ts = int((now - timedelta(days=lookback_days)).timestamp())
        to_ts = int(now.timestamp()) + 60
        deals = mt5.history_deals_get(from_ts, to_ts)
        if deals is None:
            return None
        closing_entries = {
            mt5.DEAL_ENTRY_OUT,
            mt5.DEAL_ENTRY_OUT_BY,
            mt5.DEAL_ENTRY_INOUT,
        }
        trades: list[tuple[float, datetime]] = []
        for deal in deals:
            if deal.type not in (mt5.DEAL_TYPE_BUY, mt5.DEAL_TYPE_SELL):
                continue
            if deal.entry not in closing_entries:
                continue
            pnl = (
                float(deal.profit)
                + float(deal.swap)
                + float(deal.commission)
                + float(getattr(deal, "fee", 0.0) or 0.0)
            )
            closed_at = datetime.fromtimestamp(int(deal.time), tz=timezone.utc).replace(
                tzinfo=None
            )
            trades.append((pnl, closed_at))
        trades.sort(key=lambda item: item[1], reverse=True)
        return trades[:limit]

    def get_closed_position_info(self, ticket, lookback_days: int = 7) -> Optional[dict]:
        """Return the actual close price and realized P&L for a closed position.

        Uses MT5 deal history filtered by position_id, so the result is in
        ACCOUNT currency and includes commissions/swaps. Returns None when the
        history is unavailable or the position has no closing deals.
        """
        self._ensure_connected()
        mt5 = self._mt5
        now = datetime.now(timezone.utc)
        from_ts = int((now - timedelta(days=lookback_days)).timestamp())
        to_ts = int(now.timestamp()) + 60
        deals = mt5.history_deals_get(from_ts, to_ts)
        if deals is None:
            return None
        pos_id = int(ticket)
        closing_entries = {
            mt5.DEAL_ENTRY_OUT,
            mt5.DEAL_ENTRY_OUT_BY,
            mt5.DEAL_ENTRY_INOUT,
        }
        closes = []
        total_pnl = 0.0
        for deal in deals:
            if int(getattr(deal, "position_id", 0) or 0) != pos_id:
                continue
            total_pnl += (
                float(deal.profit)
                + float(deal.swap)
                + float(deal.commission)
                + float(getattr(deal, "fee", 0.0) or 0.0)
            )
            if (
                deal.entry in closing_entries
                and deal.type in (mt5.DEAL_TYPE_BUY, mt5.DEAL_TYPE_SELL)
            ):
                closes.append(deal)
        if not closes:
            return None
        volume = sum(float(d.volume) for d in closes)
        exit_price = (
            sum(float(d.price) * float(d.volume) for d in closes) / volume
            if volume > 0
            else None
        )
        closed_at = max(
            datetime.fromtimestamp(int(d.time), tz=timezone.utc).replace(tzinfo=None)
            for d in closes
        )
        return {
            "exit_price": exit_price,
            "pnl": total_pnl,
            "closed_at": closed_at,
            "volume": volume,
        }

    def get_positions(self) -> list:
        """Get all open positions."""
        self._ensure_connected()
        positions = self._mt5.positions_get()
        if positions is None or len(positions) == 0:
            return []
        return [{
            "ticket": pos.ticket,
            "symbol": pos.symbol,
            "type": "BUY" if pos.type == 0 else "SELL",
            "volume": float(pos.volume),
            "price_open": float(pos.price_open),
            "sl": float(pos.sl),
            "tp": float(pos.tp),
            "profit": float(pos.profit),
            "comment": pos.comment,
        } for pos in positions]

    def _get_available_symbols(self) -> list[str]:
        """Get list of available symbols in MT5."""
        if not self._connected:
            return []
        symbols = self._mt5.symbols_get()
        return [s.name for s in symbols] if symbols else []


def place_order(
    symbol: str,
    order_type: str,  # "BUY" or "SELL"
    volume: float,
    stop_loss: Optional[float] = None,
    take_profit: Optional[float] = None,
    comment: str = "",
) -> Optional[int]:
    """Place an order on MT5.

    Returns (ticket, execution_price) if successful, None otherwise.
    The execution price is the broker's actual fill (result.price), which can
    differ from the requested price — callers must use it for tracking.
    """
    import MetaTrader5 as mt5

    # Get credentials from settings
    mt5_cfg = SETTINGS.mt5

    # Initialize with credentials if available
    if mt5_cfg.login and mt5_cfg.password and mt5_cfg.server:
        if not mt5.initialize(
            login=mt5_cfg.login,
            password=mt5_cfg.password,
            server=mt5_cfg.server,
        ):
            logger.error("MT5 initialize failed")
            return None
    elif not mt5.initialize():
        logger.error("MT5 initialize failed - terminal must be running")
        return None

    # Try to find the symbol (try "m" suffix first for brokers using it as standard)
    broker_symbol = symbol
    symbol_info = mt5.symbol_info(symbol)
    if symbol_info is None:
        for suffix in ["m", ".i", ".raw", ".pro", ".ecn", ".micro", ".mini"]:
            alt_symbol = f"{symbol}{suffix}"
            info = mt5.symbol_info(alt_symbol)
            if info:
                logger.info("Symbol '%s' found as '%s' in MT5 for order", symbol, alt_symbol)
                symbol_info = info
                broker_symbol = alt_symbol
                break

    if symbol_info is None:
        logger.error("Symbol %s not found", symbol)
        mt5.shutdown()
        return None

    # Get current price
    tick = mt5.symbol_info_tick(broker_symbol)
    if tick is None:
        logger.error("Failed to get tick for %s", broker_symbol)
        mt5.shutdown()
        return None

    # Determine order type and price
    if order_type.upper() == "BUY":
        order_type_mt5 = mt5.ORDER_TYPE_BUY
        price = tick.ask
    elif order_type.upper() == "SELL":
        order_type_mt5 = mt5.ORDER_TYPE_SELL
        price = tick.bid
    else:
        logger.error("Invalid order type: %s", order_type)
        mt5.shutdown()
        return None

    # Normalize volume to symbol's lot step
    lot_step = symbol_info.volume_step
    volume = round(volume / lot_step) * lot_step

    # Validate volume
    if volume < symbol_info.volume_min:
        volume = symbol_info.volume_min
    if volume > symbol_info.volume_max:
        volume = symbol_info.volume_max

    # Respect the broker's minimum stop distance for market orders.
    point = float(symbol_info.point or 0.0)
    stops_level = max(int(getattr(symbol_info, "trade_stops_level", 0) or 0), 0)
    min_stop_distance = stops_level * point

    if order_type.upper() == "BUY":
        if stop_loss is not None and stop_loss >= price:
            stop_loss = price - max(min_stop_distance, point)
        if take_profit is not None and take_profit <= price:
            take_profit = price + max(min_stop_distance, point)
        if stop_loss is not None and min_stop_distance > 0 and (price - stop_loss) < min_stop_distance:
            stop_loss = price - min_stop_distance
        if take_profit is not None and min_stop_distance > 0 and (take_profit - price) < min_stop_distance:
            take_profit = price + min_stop_distance
    else:
        if stop_loss is not None and stop_loss <= price:
            stop_loss = price + max(min_stop_distance, point)
        if take_profit is not None and take_profit >= price:
            take_profit = price - max(min_stop_distance, point)
        if stop_loss is not None and min_stop_distance > 0 and (stop_loss - price) < min_stop_distance:
            stop_loss = price + min_stop_distance
        if take_profit is not None and min_stop_distance > 0 and (price - take_profit) < min_stop_distance:
            take_profit = price - min_stop_distance

    request = {
        "action": mt5.TRADE_ACTION_DEAL,
        "symbol": broker_symbol,  # Use broker symbol (with "m" suffix if applicable)
        "volume": volume,
        "type": order_type_mt5,
        "price": price,
        "deviation": 20,  # Max slippage points
        "magic": 234000,  # Magic number for identification
        "comment": comment,
        "type_time": mt5.ORDER_TIME_GTC,  # Good Till Cancelled
        "type_filling": mt5.ORDER_FILLING_FOK,  # Fill or Kill
    }

    if stop_loss:
        request["sl"] = round(stop_loss, 5)
    if take_profit:
        request["tp"] = round(take_profit, 5)

    result = mt5.order_send(request)

    if result.retcode != mt5.TRADE_RETCODE_DONE:
        logger.error(
            "Order failed: %s (price=%.5f sl=%s tp=%s stops_level=%s point=%s retcode=%s)",
            result.comment,
            price,
            request.get("sl"),
            request.get("tp"),
            stops_level,
            point,
            result.retcode,
        )
        return None

    fill_price = float(getattr(result, "price", 0.0) or 0.0)
    logger.info(
        "Order placed: %s %s requested=%s filled=%s, ticket=%d",
        order_type, broker_symbol, price, fill_price or "n/a", result.order,
    )
    return int(result.order), fill_price


def close_position(ticket: int) -> bool:
    """Close a position by ticket number."""
    import MetaTrader5 as mt5

    # Get credentials from settings
    mt5_cfg = SETTINGS.mt5

    # Initialize with credentials if available
    if mt5_cfg.login and mt5_cfg.password and mt5_cfg.server:
        if not mt5.initialize(
            login=mt5_cfg.login,
            password=mt5_cfg.password,
            server=mt5_cfg.server,
        ):
            logger.error("MT5 initialize failed")
            return False
    elif not mt5.initialize():
        logger.error("MT5 initialize failed - terminal must be running")
        return False

    position = mt5.positions_get(ticket=ticket)
    if position is None or len(position) == 0:
        logger.error("Position %d not found", ticket)
        mt5.shutdown()
        return False

    pos = position[0]

    # Determine opposite order type
    if pos.type == mt5.POSITION_TYPE_BUY:
        close_type = mt5.ORDER_TYPE_SELL
        price = mt5.symbol_info_tick(pos.symbol).bid
    else:
        close_type = mt5.ORDER_TYPE_BUY
        price = mt5.symbol_info_tick(pos.symbol).ask

    request = {
        "action": mt5.TRADE_ACTION_DEAL,
        "symbol": pos.symbol,
        "volume": pos.volume,
        "type": close_type,
        "position": ticket,
        "price": price,
        "deviation": 20,
        "magic": 234000,
        "comment": "Close by trading AI",
        "type_time": mt5.ORDER_TIME_GTC,
        "type_filling": mt5.ORDER_FILLING_FOK,
    }

    result = mt5.order_send(request)

    if result.retcode != mt5.TRADE_RETCODE_DONE:
        logger.error("Close position failed: %s", result.comment)
        mt5.shutdown()
        return False

    logger.info("Position %d closed", ticket)
    return True


def update_position_levels(
    ticket: int,
    new_sl: Optional[float] = None,
    new_tp: Optional[float] = None,
) -> bool:
    """Update an open MT5 position's stop loss and/or take profit."""
    import MetaTrader5 as mt5

    if new_sl is None and new_tp is None:
        logger.error("No MT5 SL/TP update requested for ticket %d", ticket)
        return False

    # Get credentials from settings
    mt5_cfg = SETTINGS.mt5

    # Initialize with credentials if available
    if mt5_cfg.login and mt5_cfg.password and mt5_cfg.server:
        if not mt5.initialize(
            login=mt5_cfg.login,
            password=mt5_cfg.password,
            server=mt5_cfg.server,
        ):
            logger.error("MT5 initialize failed")
            return False
    elif not mt5.initialize():
        logger.error("MT5 initialize failed - terminal must be running")
        return False

    position = mt5.positions_get(ticket=ticket)
    if position is None or len(position) == 0:
        logger.error("Position %d not found", ticket)
        mt5.shutdown()
        return False

    pos = position[0]
    request = {
        "action": mt5.TRADE_ACTION_SLTP,
        "symbol": pos.symbol,
        "position": ticket,
        "sl": round(new_sl if new_sl is not None else float(pos.sl), 5),
        "tp": round(new_tp if new_tp is not None else float(pos.tp), 5),
    }

    result = mt5.order_send(request)
    if result.retcode != mt5.TRADE_RETCODE_DONE:
        logger.error(
            "Update position failed: %s (ticket=%d sl=%s tp=%s retcode=%s)",
            result.comment,
            ticket,
            request["sl"],
            request["tp"],
            result.retcode,
        )
        mt5.shutdown()
        return False

    logger.info(
        "Position %d levels updated: SL=%s TP=%s",
        ticket,
        request["sl"],
        request["tp"],
    )
    return True
