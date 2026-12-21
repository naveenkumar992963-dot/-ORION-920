# ORION-920 — NIFTY 50 Options Signal Desk

Colorful Streamlit dashboard for a single early-session NIFTY options decision.

## Connected code modules
- Upstox V3 REST full-market quotes for NIFTY 50 and India VIX.
- Upstox V3 intraday 1-minute NIFTY candles.
- Upstox V2 current-week NIFTY option chain, including bid/ask, volume, OI and Greeks.
- Upstox V3 WebSocket streamer for live NIFTY 50 / India VIX ticks, with automatic reconnect.
- RSS headline collection from Economic Times Markets, Mint Markets and RBI updates.
- Dashboard refreshes every 10 seconds; market REST data is cached briefly and headlines are cached for five minutes.
- One daily signal is locked in Streamlit session state after the 09:16 decision is evaluated.
- Historical Backtesting tab fetches selected-date NIFTY 1-minute candles, generates a 09:16 CE/PE bias without future-candle leakage, and checks the 09:46 close for a 30-minute directional result.

## Daily workflow
- 09:00–09:10 IST: collect available overnight context and market-moving headlines.
- 09:10–09:15 IST: assess available pre-open/market context and prepare the decision.
- 09:16 IST: evaluate NIFTY quote, opening 1-minute candle and headline context; weak agreement returns NO TRADE.
- Select a CE/PE contract only when delta, bid-ask spread, volume and OI filters pass.
- No fresh entries after 09:45 IST. Manual execution only; no order placement.

## Configure Upstox
In Streamlit Community Cloud, open App settings → Secrets and add:

```toml
UPSTOX_ACCESS_TOKEN = "your_current_access_token"
```

For local use, set the environment variable `UPSTOX_ACCESS_TOKEN`. Never commit tokens to GitHub or share them in chat. Upstox uses OAuth 2.0; access tokens may need renewal. See the official [authentication guide](https://upstox.com/developer/api-documentation/authentication/).

## Run locally
```bash
pip install -r requirements.txt
streamlit run app.py
```

## Important limitations
The first-pass directional score is a transparent heuristic, not a trained or calibrated forecasting model. The historical replay is a spot-direction test, not option-premium P&L. It uses archived NIFTY price candles and does not have historical news snapshots, so it cannot reproduce the live news component exactly. Upstox V3 1-minute history is available only for a recent limited window (about one month); older dates may not be selectable or may return no data. A single date reports only 0% or 100%; estimate meaningful accuracy across many completed trading dates. RSS keyword sentiment is a coarse headline filter, not semantic financial-news analysis. The current decision uses the live quote, opening candle and headline context; it does not yet ingest a complete global-market/GIFT Nifty pre-market dataset or run a validated predictive model. The app deliberately fails closed when required data are unavailable. Keep the dashboard running around 09:16; paper trade and validate the model before considering live use.
