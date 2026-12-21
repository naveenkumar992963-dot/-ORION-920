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
