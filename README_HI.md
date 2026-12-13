# ORION-920 AQRM — Phase 1

यह Android/Termux सहित Python environment में चलने वाला शुरुआती research data foundation है। यह अभी ट्रेडिंग सिग्नल या ऑर्डर नहीं देता।

## Install
```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env
```
`.env` में अपना Upstox access token और Upstox instrument master से verify किया हुआ NIFTY 50 index instrument key locally भरें। Token/secret GitHub पर कभी commit न करें।

## Run dashboard
```bash
streamlit run app.py
```

## Historical import
Dashboard sidebar में date range चुनकर NIFTY 1-minute history डाउनलोड करें। Upstox V3 endpoint format `/v3/historical-candle/{instrument_key}/minutes/1/{to_date}/{from_date}` है। 1–15 minute intervals के लिए अधिकतम retrieval window एक महीना है; collector 28-day chunks बनाता है। Historical minute data Jan 2022 से उपलब्ध बताया गया है। Official docs: https://upstox.com/developer/api-documentation/v3/get-historical-candle-data/

## Tests
```bash
pytest -q
```

## Android note
Termux में Streamlit local server चल सकता है; फोन के browser में Streamlit का local URL खोलें। Long downloads के दौरान Termux को background में बंद न होने दें।

## Security
- `.env` is ignored by Git.
- Never share access token, API secret, OTP or session cookies.
- Start with read-only API access; no order API exists in this project.

## Scope honesty
Phase 1 includes historical data ingestion and research primitives. Live WebSocket V3 uses Protobuf binary messages and is a separate integration task; it is not falsely marked as complete here. Options snapshots and the prediction models are also future phases. See `RESEARCH_ARCHITECTURE_HI.md`.
