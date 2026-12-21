# ORION-920 — NIFTY 50 Options Signal Desk

Colorful Streamlit dashboard for a single early-session NIFTY options decision.

## Daily workflow
- 09:00–09:10 IST: collect global cues, previous-session structure, pre-market data, futures/options-chain metrics and market-moving news.
- 09:10–09:15 IST: form a 30-minute directional view and rank liquid CE/PE contracts.
- 09:16 IST: publish BUY CE, BUY PE or NO TRADE with selected strike and expiry.
- No fresh entries after 09:45 IST. Manual execution only; no automatic order placement.

## Current status
The dashboard and safe signal-timing gate are implemented. Live Upstox integration, option-chain retrieval, a reliable news provider, model validation and strike ranking still need credentials and integration. Until these are implemented and tested, the app intentionally displays NO TRADE rather than inventing prices, news, probabilities or contracts.

## Run
```bash
pip install -r requirements.txt
streamlit run app.py
```

Never commit API tokens. Forecast confidence must be calibrated on out-of-sample historical data before use. A signal without a displayed stop-loss/target still requires independent risk control.
