# ORION-920 — NIFTY 50 Options Signal Desk

Colorful Streamlit dashboard for a single early-session NIFTY options decision.

## Data integrations
- Upstox V3 full-market quote for NIFTY 50 and India VIX.
- Upstox V3 intraday 1-minute NIFTY candles.
- Upstox V2 current-week NIFTY option chain, including market depth fields and Greeks.
- RSS headline collection from Economic Times Markets, Mint Markets and RBI updates.

## Daily workflow
- 09:00–09:10 IST: collect market context and market-moving headlines.
- 09:10–09:15 IST: assess opening context and wait for the scheduled decision.
- 09:16 IST: evaluate the available NIFTY quote, opening candle and news context; if directional agreement is weak, return NO TRADE.
- Select a CE/PE contract only when delta, bid-ask spread, volume and OI filters pass.
- No fresh entries after 09:45 IST. Manual execution only; no order placement.

## Configure secrets
In Streamlit Community Cloud, open app settings → Secrets and add:

```toml
UPSTOX_ACCESS_TOKEN = "your_current_access_token"
```

For local use, set the environment variable `UPSTOX_ACCESS_TOKEN`. Never commit tokens to GitHub or share them in chat. Upstox OAuth access tokens may need to be renewed; see the official authentication documentation.

## Run locally
```bash
pip install -r requirements.txt
streamlit run app.py
```

## Important limitations
The first-pass directional score is a transparent heuristic, not a trained, calibrated or backtested 30-minute forecasting model. RSS keyword sentiment is a coarse filter, not semantic financial-news analysis. The app deliberately fails closed when required data are unavailable. Paper trade and validate the model before considering live use.
