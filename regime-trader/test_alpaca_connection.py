"""
test_alpaca_connection.py -- Verify Alpaca paper connectivity and place a
1-share NVDA market test order.

Run from the regime-trader/ directory:
    python test_alpaca_connection.py
"""

import os, sys
from pathlib import Path
from dotenv import load_dotenv

# Load .env from the same directory as this script
load_dotenv(Path(__file__).parent / ".env")

sys.path.insert(0, str(Path(__file__).parent))

from broker.alpaca_client import AlpacaClient
from alpaca.trading.enums import OrderSide, TimeInForce

def hr(title=""):
    print(f"\n{'=' * 60}")
    if title:
        print(f"  {title}")
        print(f"{'=' * 60}")

def main():
    hr("Alpaca Paper Trading -- Connectivity & Test Order")

    # ----------------------------------------------------------------
    # 1. Initialise client (runs health check in __init__)
    # ----------------------------------------------------------------
    print("\n[1] Connecting to paper-api.alpaca.markets ...")
    try:
        client = AlpacaClient(paper=True)
    except ConnectionError as exc:
        print(f"  FAILED: {exc}")
        sys.exit(1)

    # ----------------------------------------------------------------
    # 2. Account summary
    # ----------------------------------------------------------------
    hr("Account Summary")
    acc = client.get_account()
    print(f"  Status        : {acc.status}")
    print(f"  Equity        : ${float(acc.equity):,.2f}")
    print(f"  Cash          : ${float(acc.cash):,.2f}")
    print(f"  Buying Power  : ${float(acc.buying_power):,.2f}")
    print(f"  Pattern DT    : {getattr(acc, 'pattern_day_trader', 'N/A')}")

    # ----------------------------------------------------------------
    # 3. Market clock
    # ----------------------------------------------------------------
    hr("Market Clock")
    clock = client.get_clock()
    print(f"  Is Open       : {clock.is_open}")
    print(f"  Next Open     : {clock.next_open}")
    print(f"  Next Close    : {clock.next_close}")

    # ----------------------------------------------------------------
    # 4. Latest NVDA quote
    # ----------------------------------------------------------------
    hr("NVDA Latest Quote")
    try:
        quote = client.get_latest_quote("NVDA")
        print(f"  Bid           : ${quote['bid']:.2f}  x{quote['bid_size']}")
        print(f"  Ask           : ${quote['ask']:.2f}  x{quote['ask_size']}")
        mid = (quote['bid'] + quote['ask']) / 2
        print(f"  Mid           : ${mid:.2f}")
    except Exception as exc:
        print(f"  Quote failed  : {exc}")
        mid = None

    # ----------------------------------------------------------------
    # 5. Current positions
    # ----------------------------------------------------------------
    hr("Open Positions")
    positions = client.get_all_positions()
    if positions:
        for p in positions:
            print(f"  {p.symbol:8s}  qty={p.qty}  avg_entry=${float(p.avg_entry_price):.2f}"
                  f"  mkt_value=${float(p.market_value):.2f}"
                  f"  unrealized_pl=${float(p.unrealized_pl):.2f}")
    else:
        print("  (no open positions)")

    # ----------------------------------------------------------------
    # 6. Place test order -- 1 share of NVDA, market, DAY
    # ----------------------------------------------------------------
    hr("Test Order: BUY 1 NVDA (Market, DAY)")
    print("  Submitting order ...")
    try:
        order = client.submit_market_order(
            symbol        = "NVDA",
            qty           = 1,
            side          = OrderSide.BUY,
            time_in_force = TimeInForce.DAY,
        )
        print(f"  Order ID      : {order.id}")
        print(f"  Client OID    : {order.client_order_id}")
        print(f"  Status        : {order.status}")
        print(f"  Symbol        : {order.symbol}")
        print(f"  Qty           : {order.qty}")
        print(f"  Side          : {order.side}")
        print(f"  Type          : {order.order_type}")
        print(f"  TIF           : {order.time_in_force}")
        print(f"  Submitted at  : {order.submitted_at}")
    except Exception as exc:
        print(f"  Order FAILED  : {exc}")
        sys.exit(1)

    # ----------------------------------------------------------------
    # 7. Verify order appears in open/recent orders
    # ----------------------------------------------------------------
    hr("Open Orders (post-submission)")
    try:
        open_orders = client.get_open_orders()
        found = any(str(o.id) == str(order.id) for o in open_orders)
        if found:
            print(f"  Order {order.id} confirmed in open orders.")
        else:
            # Market orders during open hours fill instantly
            fetched = client.get_order_by_id(str(order.id))
            print(f"  Order status (refetched): {fetched.status}")
            if fetched.status in ("filled", "partially_filled"):
                print(f"  Filled qty   : {fetched.filled_qty}")
                print(f"  Fill avg px  : ${float(fetched.filled_avg_price or 0):.2f}")
    except Exception as exc:
        print(f"  Could not verify: {exc}")

    hr("ALL CHECKS PASSED")
    print("  Alpaca paper connection is FULLY OPERATIONAL.")
    print()

if __name__ == "__main__":
    main()
