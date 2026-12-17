# ORION-920 AQRM

NIFTY 50 options research and manual decision-support dashboard.

## Current architecture

- Streamlit dashboard refreshes automatically; no manual refresh is required for the dashboard UI.
- Official Upstox Python SDK Market Data Feed V3 WebSocket streams NIFTY spot and I1 OHLC updates.
- Selected-expiry option-chain structure is refreshed through Upstox REST; option contracts are subscribed to the WebSocket for live LTP, bid/ask, OI, IV and Greeks where provided by the feed.
- WebSocket reconnect is enabled. A disconnected or stale underlying feed forces the signal panel to **NO TRADE**.
- 1-minute, 3-minute and 5-minute completed candles are evaluated independently. A research candidate requires all three validated timeframes to agree.
- Option selection filters for usable bid/ask, liquidity, open interest, delta and spread.
- Contract lot size is looked up from Upstox option-contract metadata. A one-lot trade is blocked when its estimated stop risk exceeds the configured risk budget.
- Historical research, data-quality checks, walk-forward validation and backtesting modules remain available.
- The app is research-only and manual-execution only. It does not place, modify or cancel orders.

## Streamlit secrets

Configure these in Streamlit Community Cloud → App → Settings → Secrets:

```toml
UPSTOX_ACCESS_TOKEN = "your_daily_access_token"
NIFTY_INSTRUMENT_KEY = "NSE_INDEX|Nifty 50"
ORION_DB_PATH = "data/orion920.sqlite3"
```

Never commit access tokens or other credentials to GitHub. Upstox access tokens need to be refreshed according to Upstox authentication rules.

## Risk model defaults

- Trading capital used by the signal risk gate: ₹32,000
- Maximum planned risk per trade: 2% (₹640)
- Quantity is rounded down to the verified contract lot size.
- The current premium stop/target percentages are still research assumptions; they are not statistically validated exit rules.
- If one lot exceeds the risk budget, the signal is **NO TRADE**.

## Important operating notes

1. The WebSocket runs in the Streamlit server process. Streamlit hosting may restart or sleep the app; after a restart the feed must reconnect.
2. The option-chain endpoint is used to refresh expiry/contract structure; live option quotes are updated from the WebSocket where available. If a contract quote is not fresh, it is excluded from signal selection.
3. A market-data connection alone does not prove a profitable strategy. Validate with out-of-sample tests, realistic brokerage/taxes, slippage and paper trading before considering live decisions.
4. Never treat historical holdout accuracy as the probability that the next trade will win.
5. No system can guarantee maximum profit or prevent losses.

## Tests

GitHub Actions compiles the app/modules and runs the pytest suite on pushes and pull requests to `main`.
