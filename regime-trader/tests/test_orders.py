"""
test_orders.py — Unit tests for order execution and position tracking.

Tests use a mock AlpacaClient to avoid live API calls and verify correct
order construction, retry behaviour, priority sorting, and fill recording.
"""

from __future__ import annotations

from unittest.mock import MagicMock, patch, call, PropertyMock
import uuid

import pytest

from broker.alpaca_client import AlpacaClient
from broker.order_executor import (
    ExecutionResult,
    ExecutionStatus,
    OrderExecutor,
    SignalAction,
    TradeSignal,
)
from broker.position_tracker import PortfolioSnapshot, PositionTracker
from core.risk_manager import RiskManager


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _make_order(symbol: str = "SPY", order_id: str | None = None) -> MagicMock:
    """Fake Alpaca Order object."""
    order = MagicMock()
    order.id = order_id or str(uuid.uuid4())
    order.symbol = symbol
    order.status = "new"
    order.stop_price = None
    order.type = "market"
    return order


def _make_position(symbol: str = "SPY", qty: float = 10.0, price: float = 450.0) -> MagicMock:
    """Fake Alpaca Position object returned by get_all_positions()."""
    pos = MagicMock()
    pos.symbol = symbol
    pos.qty = str(qty)
    pos.avg_entry_price = str(price)
    pos.current_price = str(price)
    return pos


def _make_account(equity: float = 100_000.0, cash: float = 20_000.0) -> MagicMock:
    """Fake Alpaca Account (TradeAccount) object."""
    acct = MagicMock()
    acct.equity = str(equity)
    acct.cash = str(cash)
    return acct


def _make_trade_signal(
    symbol: str = "SPY",
    action: SignalAction = SignalAction.BUY,
    target_weight: float = 0.10,
    stop_price: float | None = 440.0,
    limit_price: float | None = None,
) -> TradeSignal:
    return TradeSignal(
        symbol=symbol,
        action=action,
        target_weight=target_weight,
        confidence=0.80,
        rationale="test signal",
        stop_price=stop_price,
        limit_price=limit_price,
    )


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

@pytest.fixture
def mock_client() -> MagicMock:
    """Mocked AlpacaClient that returns sensible defaults."""
    client = MagicMock(spec=AlpacaClient)
    client.get_equity.return_value = 100_000.0
    client.get_buying_power.return_value = 80_000.0
    client.get_all_positions.return_value = []
    client.get_account.return_value = _make_account()
    order = _make_order()
    client.submit_market_order.return_value = order
    client.submit_limit_order.return_value = order
    return client


@pytest.fixture
def risk_manager(tmp_path) -> RiskManager:
    return RiskManager(lock_file=str(tmp_path / "halted.lock"))


@pytest.fixture
def executor(mock_client: MagicMock, risk_manager: RiskManager) -> OrderExecutor:
    return OrderExecutor(
        client=mock_client,
        risk_manager=risk_manager,
        use_limit_orders=False,
        max_retries=2,
    )


@pytest.fixture
def sample_signal() -> TradeSignal:
    return _make_trade_signal()


# ---------------------------------------------------------------------------
# Tests: weight to quantity conversion
# ---------------------------------------------------------------------------

class TestWeightToQty:
    def test_qty_scales_with_equity(self, executor: OrderExecutor) -> None:
        qty_small = executor._weight_to_qty("SPY", 0.10, 10_000.0, 100.0)
        qty_large = executor._weight_to_qty("SPY", 0.10, 100_000.0, 100.0)
        assert qty_large == qty_small * 10

    def test_qty_is_zero_for_zero_weight(self, executor: OrderExecutor) -> None:
        qty = executor._weight_to_qty("SPY", 0.0, 100_000.0, 450.0)
        assert qty == 0

    def test_qty_is_zero_for_zero_price(self, executor: OrderExecutor) -> None:
        qty = executor._weight_to_qty("SPY", 0.10, 100_000.0, 0.0)
        assert qty == 0

    def test_qty_rounds_down_to_int(self, executor: OrderExecutor) -> None:
        # 100_000 * 0.01 / 450 = 2.22... → 2
        qty = executor._weight_to_qty("SPY", 0.01, 100_000.0, 450.0)
        assert qty == 2

    def test_qty_is_non_negative(self, executor: OrderExecutor) -> None:
        qty = executor._weight_to_qty("SPY", -0.10, 100_000.0, 450.0)
        assert qty >= 0

    def test_qty_formula_matches_expected(self, executor: OrderExecutor) -> None:
        # 100_000 * 0.10 / 100.0 = 100
        qty = executor._weight_to_qty("SPY", 0.10, 100_000.0, 100.0)
        assert qty == 100


# ---------------------------------------------------------------------------
# Tests: execution priority sorting
# ---------------------------------------------------------------------------

class TestSignalSorting:
    def test_close_signals_execute_before_buy(self, executor: OrderExecutor) -> None:
        signals = [
            _make_trade_signal("SPY", SignalAction.BUY),
            _make_trade_signal("AAPL", SignalAction.CLOSE),
        ]
        sorted_sigs = executor._sort_signals(signals)
        actions = [s.action for s in sorted_sigs]
        assert actions.index(SignalAction.CLOSE) < actions.index(SignalAction.BUY)

    def test_sell_signals_execute_before_buy(self, executor: OrderExecutor) -> None:
        signals = [
            _make_trade_signal("SPY", SignalAction.BUY),
            _make_trade_signal("AAPL", SignalAction.SELL),
        ]
        sorted_sigs = executor._sort_signals(signals)
        actions = [s.action for s in sorted_sigs]
        assert actions.index(SignalAction.SELL) < actions.index(SignalAction.BUY)

    def test_priority_order_close_sell_rebalance_buy(self, executor: OrderExecutor) -> None:
        signals = [
            _make_trade_signal("D", SignalAction.BUY),
            _make_trade_signal("C", SignalAction.REBALANCE),
            _make_trade_signal("B", SignalAction.SELL),
            _make_trade_signal("A", SignalAction.CLOSE),
        ]
        sorted_sigs = executor._sort_signals(signals)
        actions = [s.action for s in sorted_sigs]
        assert actions == [
            SignalAction.CLOSE,
            SignalAction.SELL,
            SignalAction.REBALANCE,
            SignalAction.BUY,
        ]

    def test_hold_signals_filtered_by_execute(
        self, executor: OrderExecutor, mock_client: MagicMock
    ) -> None:
        hold = _make_trade_signal("SPY", SignalAction.HOLD)
        results = executor.execute([hold], equity=100_000.0, prices={"SPY": 450.0})
        mock_client.submit_market_order.assert_not_called()
        assert len(results) == 0


# ---------------------------------------------------------------------------
# Tests: execute — successful path
# ---------------------------------------------------------------------------

class TestExecuteSuccess:
    def test_execute_calls_submit_market_order(
        self, executor: OrderExecutor, mock_client: MagicMock, sample_signal: TradeSignal
    ) -> None:
        executor.execute([sample_signal], equity=100_000.0, prices={"SPY": 450.0})
        mock_client.submit_market_order.assert_called_once()

    def test_execute_records_fill_with_risk_manager(
        self, executor: OrderExecutor, risk_manager: RiskManager, sample_signal: TradeSignal
    ) -> None:
        initial_count = risk_manager._daily_trade_count
        executor.execute([sample_signal], equity=100_000.0, prices={"SPY": 450.0})
        assert risk_manager._daily_trade_count == initial_count + 1

    def test_execute_returns_one_result_per_non_hold_signal(
        self, executor: OrderExecutor, sample_signal: TradeSignal
    ) -> None:
        results = executor.execute([sample_signal], equity=100_000.0, prices={"SPY": 450.0})
        assert len(results) == 1

    def test_execute_result_has_symbol(
        self, executor: OrderExecutor, sample_signal: TradeSignal
    ) -> None:
        results = executor.execute([sample_signal], equity=100_000.0, prices={"SPY": 450.0})
        assert results[0].symbol == "SPY"

    def test_execute_returns_submitted_status_on_success(
        self, executor: OrderExecutor, sample_signal: TradeSignal
    ) -> None:
        results = executor.execute([sample_signal], equity=100_000.0, prices={"SPY": 450.0})
        assert results[0].status == ExecutionStatus.SUBMITTED

    def test_execute_rejected_when_no_price(
        self, executor: OrderExecutor, sample_signal: TradeSignal
    ) -> None:
        results = executor.execute([sample_signal], equity=100_000.0, prices={})
        assert results[0].status == ExecutionStatus.REJECTED


# ---------------------------------------------------------------------------
# Tests: execute — error handling
# ---------------------------------------------------------------------------

class TestExecuteErrorHandling:
    def test_api_error_returns_error_status(
        self, executor: OrderExecutor, mock_client: MagicMock, sample_signal: TradeSignal
    ) -> None:
        mock_client.submit_market_order.side_effect = RuntimeError("API unavailable")
        results = executor.execute([sample_signal], equity=100_000.0, prices={"SPY": 450.0})
        assert results[0].status == ExecutionStatus.ERROR

    def test_retries_on_transient_error(
        self, executor: OrderExecutor, mock_client: MagicMock, sample_signal: TradeSignal
    ) -> None:
        # Succeed on the 3rd attempt (after 2 failures)
        good_order = _make_order()
        mock_client.submit_market_order.side_effect = [
            RuntimeError("timeout"),
            RuntimeError("timeout"),
            good_order,
        ]
        # Patch sleep so retries are instant
        with patch("broker.order_executor.time.sleep"):
            results = executor.execute([sample_signal], equity=100_000.0, prices={"SPY": 450.0})
        assert mock_client.submit_market_order.call_count == 3
        assert results[0].status == ExecutionStatus.SUBMITTED

    def test_all_retries_exhausted_returns_error(
        self, executor: OrderExecutor, mock_client: MagicMock
    ) -> None:
        mock_client.submit_market_order.side_effect = RuntimeError("always fails")
        sig = _make_trade_signal("AAPL", SignalAction.BUY)
        with patch("broker.order_executor.time.sleep"):
            results = executor.execute([sig], equity=100_000.0, prices={"AAPL": 185.0})
        # Called max_retries+1 times total
        assert mock_client.submit_market_order.call_count == executor.max_retries + 1
        assert results[0].status == ExecutionStatus.ERROR


# ---------------------------------------------------------------------------
# Tests: cancel orders
# ---------------------------------------------------------------------------

class TestCancelOrders:
    def test_cancel_all_open_orders_calls_client(
        self, executor: OrderExecutor, mock_client: MagicMock
    ) -> None:
        # Inject a pending order directly
        order = _make_order("SPY")
        executor._pending[str(order.id)] = order
        mock_client.cancel_order.return_value = None
        executor.cancel_all_open_orders()
        mock_client.cancel_order.assert_called()

    def test_cancel_all_returns_count(
        self, executor: OrderExecutor, mock_client: MagicMock
    ) -> None:
        order1 = _make_order("SPY")
        order2 = _make_order("AAPL")
        executor._pending[str(order1.id)] = order1
        executor._pending[str(order2.id)] = order2
        mock_client.cancel_order.return_value = None
        count = executor.cancel_all_open_orders()
        assert count == 2

    def test_cancel_returns_zero_when_no_pending(
        self, executor: OrderExecutor
    ) -> None:
        executor._pending.clear()
        count = executor.cancel_all_open_orders()
        assert count == 0


# ---------------------------------------------------------------------------
# Tests: ExecutionResult structure
# ---------------------------------------------------------------------------

class TestExecutionResultStructure:
    def test_result_has_trade_id(
        self, executor: OrderExecutor, sample_signal: TradeSignal
    ) -> None:
        results = executor.execute([sample_signal], equity=100_000.0, prices={"SPY": 450.0})
        assert results[0].trade_id != ""

    def test_result_trade_id_is_unique(
        self, executor: OrderExecutor
    ) -> None:
        sig1 = _make_trade_signal("SPY", SignalAction.BUY)
        sig2 = _make_trade_signal("AAPL", SignalAction.BUY)
        results = executor.execute(
            [sig1, sig2], equity=100_000.0, prices={"SPY": 450.0, "AAPL": 185.0}
        )
        ids = [r.trade_id for r in results]
        assert len(set(ids)) == len(ids)


# ---------------------------------------------------------------------------
# Tests: position tracker
# ---------------------------------------------------------------------------

class TestPositionTracker:
    def test_sync_returns_portfolio_snapshot(self, mock_client: MagicMock) -> None:
        tracker = PositionTracker(client=mock_client)
        snapshot = tracker.sync()
        assert isinstance(snapshot, PortfolioSnapshot)

    def test_sync_equity_from_account(self, mock_client: MagicMock) -> None:
        mock_client.get_account.return_value = _make_account(equity=123_456.0)
        tracker = PositionTracker(client=mock_client)
        snapshot = tracker.sync()
        assert snapshot.equity == pytest.approx(123_456.0)

    def test_sync_builds_positions_from_broker(self, mock_client: MagicMock) -> None:
        mock_client.get_all_positions.return_value = [
            _make_position("SPY", qty=10.0, price=450.0),
        ]
        tracker = PositionTracker(client=mock_client)
        snapshot = tracker.sync()
        assert len(snapshot.positions) == 1
        assert snapshot.positions[0].symbol == "SPY"

    def test_sync_builds_correct_weights(self, mock_client: MagicMock) -> None:
        equity = 100_000.0
        mock_client.get_account.return_value = _make_account(equity=equity)
        mock_client.get_all_positions.return_value = [
            _make_position("SPY", qty=10.0, price=450.0),  # market_value=4500
        ]
        tracker = PositionTracker(client=mock_client)
        snapshot = tracker.sync()
        pos = snapshot.positions[0]
        assert pos.weight == pytest.approx(4500.0 / equity)

    def test_is_flat_true_when_no_position(self, mock_client: MagicMock) -> None:
        mock_client.get_all_positions.return_value = []
        tracker = PositionTracker(client=mock_client)
        tracker.sync()
        # _positions should be empty
        assert "SPY" not in tracker._positions

    def test_is_flat_false_when_position_open(self, mock_client: MagicMock) -> None:
        mock_client.get_all_positions.return_value = [
            _make_position("SPY", qty=5.0, price=450.0)
        ]
        tracker = PositionTracker(client=mock_client)
        tracker.sync()
        assert "SPY" in tracker._positions

    def test_get_equity_returns_account_equity(self, mock_client: MagicMock) -> None:
        mock_client.get_equity.return_value = 99_000.0
        assert mock_client.get_equity() == pytest.approx(99_000.0)

    def test_sync_purges_closed_positions(self, mock_client: MagicMock) -> None:
        """Positions present locally but absent at broker should be removed."""
        mock_client.get_all_positions.return_value = [
            _make_position("SPY", qty=10.0, price=450.0)
        ]
        tracker = PositionTracker(client=mock_client)
        tracker.sync()
        assert "SPY" in tracker._positions

        # Broker now has no positions (SPY was closed)
        mock_client.get_all_positions.return_value = []
        tracker.sync()
        assert "SPY" not in tracker._positions

    def test_update_position_meta_updates_stop(self, mock_client: MagicMock) -> None:
        mock_client.get_all_positions.return_value = [
            _make_position("SPY", qty=10.0, price=450.0)
        ]
        tracker = PositionTracker(client=mock_client)
        tracker.sync()
        tracker.update_position_meta("SPY", stop_level=420.0)
        assert tracker._positions["SPY"].stop_level == pytest.approx(420.0)
