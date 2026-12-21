from datetime import time

RESEARCH_START=time(9,0)
SIGNAL_TIME=time(9,16)
ENTRY_CUTOFF=time(9,45)

def score_market(quote, candles_1m, news_score=0):
    """Directional bias is always CE or PE when valid market inputs exist."""
    if not quote or len(candles_1m)<1:
        return {"side":"SIGNAL UNAVAILABLE","score":0,"confidence":"Unavailable","reason":"Live NIFTY quote or opening 1-minute candle is missing; do not trade on fabricated data."}
    ohlc=quote.get("ohlc") or {}
    ltp=float(quote.get("last_price") or 0)
    day_open=float(ohlc.get("open") or 0)
    prev_close=float(quote.get("prev_close_price") or ohlc.get("close") or 0)
    if not all((ltp,day_open,prev_close)):
        return {"side":"SIGNAL UNAVAILABLE","score":0,"confidence":"Unavailable","reason":"NIFTY quote is missing LTP, open or previous close."}
    gap=(day_open-prev_close)/prev_close*100
    move=(ltp-day_open)/day_open*100
    first=candles_1m[-1]
    candle_open=float(first[1]); candle_close=float(first[4])
    candle_move=(candle_close-candle_open)/candle_open*100 if candle_open else 0
    score=0.0
    score += 1 if gap>0.12 else -1 if gap< -0.12 else 0
    score += 1 if move>0.08 else -1 if move< -0.08 else 0
    score += 1 if candle_move>0.04 else -1 if candle_move< -0.04 else 0
    score += max(-0.5,min(0.5,float(news_score)*0.15))
    # In a neutral score, choose the side from the combined price-direction evidence.
    directional_tiebreak = move*0.50 + gap*0.25 + candle_move*0.25
    if score>0: side="BUY CE"
    elif score<0: side="BUY PE"
    else: side="BUY CE" if directional_tiebreak>=0 else "BUY PE"
    confidence="Strong" if abs(score)>=2.5 else "Moderate" if abs(score)>=1.5 else "Weak"
    details=f"Gap {gap:+.2f}% • Open se move {move:+.2f}% • Latest 1m {candle_move:+.2f}% • News context {news_score:+d}"
    reason=f"Directional bias generated ({confidence} confidence). " + details
    return {"side":side,"score":round(score,2),"confidence":confidence,"gap_pct":round(gap,3),"move_pct":round(move,3),"candle_pct":round(candle_move,3),"reason":reason}

def choose_option(chain_rows,side):
    option_side="call_options" if side=="BUY CE" else "put_options" if side=="BUY PE" else None
    if not option_side: return None
    candidates=[]
    for row in chain_rows:
        opt=row.get(option_side) or {}
        md=opt.get("market_data") or {}
        gr=opt.get("option_greeks") or {}
        ltp=float(md.get("ltp") or 0); bid=float(md.get("bid_price") or 0); ask=float(md.get("ask_price") or 0)
        delta=abs(float(gr.get("delta") or 0)); volume=float(md.get("volume") or 0); oi=float(md.get("oi") or 0)
        if not opt.get("instrument_key") or ltp<=0 or bid<=0 or ask<=0 or ask<bid or volume<=0 or oi<=0: continue
        spread=(ask-bid)/((ask+bid)/2) if ask+bid else 1
        if not 0.35<=delta<=0.70 or spread>0.08: continue
        rank=abs(delta-0.50)*2 + spread*5 - min(volume,1_000_000)/1_000_000*0.15 - min(oi,5_000_000)/5_000_000*0.10
        candidates.append((rank,{"instrument_key":opt["instrument_key"],"strike":row.get("strike_price"),"type":"CE" if side=="BUY CE" else "PE","expiry":row.get("expiry"),"ltp":ltp,"bid":bid,"ask":ask,"delta":round(delta,3),"iv":gr.get("iv"),"volume":int(volume),"oi":int(oi),"spread_pct":round(spread*100,2)}))
    return sorted(candidates,key=lambda x:x[0])[0][1] if candidates else None


def backtest_30m(candles_1m, previous_close):
    """Replay the existing directional rules at 09:16 and score the next 30 minutes.

    Uses only candles ending by 09:16 to create the signal. The 09:45 candle
    close is accessed only for outcome evaluation (30 minutes after 09:16).
    """
    from datetime import datetime
    from zoneinfo import ZoneInfo

    tz=ZoneInfo("Asia/Kolkata")
    parsed=[]
    for candle in candles_1m or []:
        try:
            ts=datetime.fromisoformat(str(candle[0])).astimezone(tz)
            parsed.append((ts,candle))
        except (ValueError, TypeError, IndexError):
            continue
    parsed.sort(key=lambda item:item[0])
    session=[(ts,c) for ts,c in parsed if ts.date()==(parsed[0][0].date() if parsed else None)]
    if not session:
        return {"available":False,"reason":"Selected date par 1-minute candles nahi mile."}

    # Candle starting 09:15 closes at 09:16; it is the last input to the signal.
    signal_bar=next(((ts,c) for ts,c in session if ts.hour==9 and ts.minute==15),None)
    target_bar=next(((ts,c) for ts,c in session if ts.hour==9 and ts.minute==45),None)
    if signal_bar is None:
        return {"available":False,"reason":"09:15–09:16 signal candle missing; is date ka fair 09:16 backtest possible nahi."}
    if target_bar is None:
        return {"available":False,"reason":"09:45–09:46 outcome candle missing; 30-minute result verify nahi ho sakta."}
    if not previous_close or float(previous_close)<=0:
        return {"available":False,"reason":"Previous trading day ka closing price available nahi."}

    day_open=float(session[0][1][1])
    entry=float(signal_bar[1][4])
    exit_price=float(target_bar[1][4])
    if not all((day_open,entry,exit_price)):
        return {"available":False,"reason":"Historical OHLC data incomplete."}

    gap=(day_open-float(previous_close))/float(previous_close)*100
    move=(entry-day_open)/day_open*100
    c_open=float(signal_bar[1][1])
    c_close=float(signal_bar[1][4])
    candle_move=(c_close-c_open)/c_open*100 if c_open else 0
    score=0.0
    score += 1 if gap>0.12 else -1 if gap< -0.12 else 0
    score += 1 if move>0.08 else -1 if move< -0.08 else 0
    score += 1 if candle_move>0.04 else -1 if candle_move< -0.04 else 0
    directional_tiebreak=move*0.50+gap*0.25+candle_move*0.25
    side="BUY CE" if (score>0 or (score==0 and directional_tiebreak>=0)) else "BUY PE"
    confidence="Strong" if abs(score)>=2.5 else "Moderate" if abs(score)>=1.5 else "Weak"
    change_pct=(exit_price-entry)/entry*100
    correct=(change_pct>0 if side=="BUY CE" else change_pct<0)
    return {
        "available":True,"side":side,"confidence":confidence,"score":round(score,2),
        "signal_time":"09:16","entry_price":round(entry,2),"exit_time":"09:46",
        "exit_price":round(exit_price,2),"change_pct":round(change_pct,3),
        "result":"CORRECT" if correct else "WRONG","accuracy":100.0 if correct else 0.0,
        "gap_pct":round(gap,3),"move_pct":round(move,3),"candle_pct":round(candle_move,3),
        "reason":"Historical replay using the same price-based directional scoring thresholds."
    }
