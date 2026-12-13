# ORION-920 AQRM — Final Mathematical Architecture

## Objective
At 09:20 IST, using only information available by the decision timestamp, estimate NIFTY direction and the distribution of the next 15-minute spot return; then evaluate liquid CE/PE contracts for a manual signal. No automatic order placement.

## Layer 0 — Research contract and leakage control
- Decision timestamp: 09:20 IST.
- Opening feature window: five complete 1-minute bars beginning 09:15 through 09:19.
- Forecast horizon: 15 minutes after the decision timestamp (define target precisely as the 09:35 close using timestamp convention in the dataset).
- All training/validation/test splits are chronological and grouped by trading date.
- No future candles, future option quotes, revised full-day volume, or future-derived indicators may enter the 09:20 feature vector.
- Use point-in-time instrument master, expiry, strike and quote data where available.

## Layer 1 — Data
NIFTY index OHLCV, futures OHLCV/OI, option contract quotes and Greeks/IV where supplied, India VIX, and breadth only when a reliable point-in-time source is available. Store exchange timestamps in Asia/Kolkata and preserve raw payloads or source identifiers for audit.

## Layer 2 — Features
Returns: r_t = P_t/P_(t-1)-1; log returns: ln(P_t/P_(t-1)); candle range/body/close location; opening gap vs prior close; VWAP deviation; relative volume using the same time-of-day historical baseline; realized volatility; ATR; distance to prior-day levels; futures basis; option-chain OI/volume/IV changes. Derivatives of price are noisy; use smoothed finite differences and test incremental value.

## Layer 3 — Statistical research
Rolling mean and standard deviation; z-scores; conditional historical frequencies for similar opening regimes; confidence intervals; bootstrap uncertainty. Avoid assuming normally distributed returns without diagnostics.

## Layer 4 — Regime and information theory
- Regime labels: trend-up, trend-down, range, high-volatility/uncertain.
- Start with transparent rules and compare with a Hidden Markov Model; do not call a simple transition table a predictive Markov regime model unless states are defined and estimated.
- Entropy H = -sum p_i log(p_i) is an uncertainty diagnostic, not a direction predictor by itself.
- Bayesian updates require explicit likelihood estimation and smoothing; avoid double-counting correlated indicators.

## Layer 5 — Direction probability
Baseline: multinomial logistic regression for UP/DOWN/FLAT. Candidates: calibrated tree models (Random Forest / XGBoost if installed). Blend only if chronological validation shows improvement. Calibrate with isotonic or Platt calibration on a separate chronological calibration window. Report Brier score, log loss, reliability curve, precision by signal bucket, and coverage.

## Layer 6 — 15-minute point forecast
Predict the 09:20-to-09:35 return, then convert to points: predicted_points = spot_0920 * predicted_return. Use robust regression / gradient boosting and quantile regression for 10th/50th/90th percentile forecasts. Report MAE, median absolute error, interval coverage and directional hit rate. Forecast intervals are not guaranteed trading ranges.

## Layer 7 — Options valuation
Select contracts using point-in-time chain snapshots. Evaluate delta, gamma, theta, vega, IV, bid-ask spread, depth, volume, OI, expiry and transaction costs. Black-Scholes is a reference model, not a direct truth for short-dated index options; compare model value with market quote and use Greeks/IV as sensitivities. Estimate premium P&L under spot/IV/time scenarios, including spread, slippage, brokerage and statutory charges.

## Layer 8 — Decision and risk
Decision candidates: BUY CE, BUY PE, NO TRADE. Require calibrated directional probability, positive expected net value, acceptable forecast uncertainty, adequate liquidity and predefined loss limit. Entropy/regime disagreement or feed staleness forces NO TRADE. Signals remain manual only.

## Validation protocol
1. Build a clean historical dataset and validate timestamps, missing bars, duplicates, OHLC invariants and corporate/instrument changes.
2. Use walk-forward splits by date; never random-shuffle time series.
3. Keep a final untouched test period.
4. Compare against naive baselines: always-flat, opening-range breakout, and simple logistic model.
5. Include transaction costs and realistic execution assumptions.
6. Track model drift, calibration, drawdown and performance by regime.
7. Paper trade before considering any live use.

## Phase 1 implementation status
Implemented in this starter: Upstox Historical Candle V3 downloader, SQLite candle/option quote/run schema, OHLC validation, leakage-aware descriptive feature functions, 5-bar opening snapshot function, and a Streamlit data dashboard.
Not yet implemented: live WebSocket Protobuf decoder, option-chain snapshot ingestion, trained ML/regime models, probability calibration, point forecast, option selector, and trading signals. These are later phases and must not be represented as active functionality.
