import os
from datetime import datetime, time, timedelta
from zoneinfo import ZoneInfo
import streamlit as st
import pandas as pd
from streamlit_autorefresh import st_autorefresh
from orion920.upstox import UpstoxClient
from orion920.news import fetch_news
from orion920.engine import score_market, choose_option
from orion920.backtest import backtest_30m
from orion920.historical_news import fetch_previous_day_news
from orion920.stream import UpstoxLiveFeed

IST = ZoneInfo("Asia/Kolkata")
st.set_page_config(page_title="ORION-920 | Signal Desk", page_icon="⚡", layout="wide")
st.markdown("""<style>
.stApp{background:radial-gradient(circle at 10% 0%,#172554,#080d1c 48%,#050914);color:#edf2ff}
.block-container{padding-top:1.2rem;max-width:1450px}
[data-testid=stMetric]{background:linear-gradient(135deg,#1e3a8a,#0f172a);border:1px solid #334779;padding:16px;border-radius:16px}
.hero{background:linear-gradient(110deg,#172554,#312e81,#0f766e);border:1px solid #40538d;padding:24px;border-radius:22px;margin-bottom:18px}
.panel{background:#0f172a;border:1px solid #26365f;border-radius:18px;padding:18px}
.muted{color:#94a3b8;font-size:.88rem}.signal{font-size:2rem;font-weight:850}
</style>""", unsafe_allow_html=True)

def get_secret(name):
    try:
        value = st.secrets.get(name, "")
        if value:
            return str(value)
    except Exception:
        pass
    return os.getenv(name, "")

@st.cache_resource
def get_live_feed(access_token):
    return UpstoxLiveFeed(access_token)

@st.cache_data(ttl=15)
def load_market(access_token):
    api=UpstoxClient(access_token)
    quotes=api.quotes(["NSE_INDEX|Nifty 50","NSE_INDEX|India VIX"])
    return quotes.get("NSE_INDEX:Nifty 50") or {}, api.candles(1), api.option_chain("current_week")

@st.cache_data(ttl=300)
def load_news():
    return fetch_news()

@st.cache_data(ttl=3600)
def load_backtest_day(access_token, selected_date):
    api=UpstoxClient(access_token)
    day=selected_date.isoformat()
    return api.historical_candles(day,unit="minutes",interval=5,from_date=day)

@st.cache_data(ttl=3600)
def load_previous_day_news(selected_date):
    return fetch_previous_day_news(selected_date)


now = datetime.now(IST)
st_autorefresh(interval=10000, key="orion-live-refresh")
st.markdown('<div class="hero"><h1>⚡ ORION-920 SIGNAL DESK</h1><p>NIFTY 50 • OPTIONS • Morning intelligence • Manual execution</p></div>', unsafe_allow_html=True)
a,b,c,d = st.columns(4)
a.metric("IST CLOCK", now.strftime("%I:%M:%S %p"))
b.metric("RESEARCH", "09:00–09:10")
c.metric("FIXED SIGNAL", "09:16 AM")
d.metric("ENTRY CUTOFF", "09:45 AM")

token = get_secret("UPSTOX_ACCESS_TOKEN")
if not token:
    st.error("Upstox token not configured. Add UPSTOX_ACCESS_TOKEN in Streamlit Secrets.")
    st.info("Streamlit Cloud → App settings → Secrets. Local run: set UPSTOX_ACCESS_TOKEN as an environment variable.")
    st.stop()

feed = get_live_feed(token)
feed.start()
feed_state = feed.snapshot()
if st.button("↻ Refresh live market + news", type="primary", use_container_width=True):
    st.cache_data.clear()

news = load_news()
spot_quote, candles, chain = {}, [], []
market_error = None
try:
    spot_quote, candles, chain = load_market(token)
except Exception as exc:
    market_error = str(exc)

signal = {"side":"SIGNAL PENDING", "score":0, "reason":"Waiting for the fixed decision time."}
selected = None
clock = now.time()
day_key = now.date().isoformat()
saved = st.session_state.get("orion_daily_signal")
if saved and saved.get("date") == day_key:
    signal, selected = saved["signal"], saved["selected"]
elif clock < time(9,0):
    signal["reason"] = "Research window opens at 09:00 AM IST."
elif clock < time(9,16):
    signal["reason"] = "Morning research in progress. Fixed signal is locked until 09:16 AM."
elif clock > time(9,45):
    signal["reason"] = "Fresh-entry window closed for today."
elif market_error:
    signal = {"side":"SIGNAL UNAVAILABLE", "score":0, "reason":f"Market data error: {market_error}"}
else:
    signal = score_market(spot_quote, candles, news["score"] if news["available"] else 0)
    if signal["side"] in ("BUY CE", "BUY PE"):
        selected = choose_option(chain, signal["side"])
        if selected:
            feed.subscribe([selected["instrument_key"]], "full")
        else:
            signal["reason"] += " Directional bias is available, but no option contract passed liquidity/spread filters."
    st.session_state["orion_daily_signal"] = {"date":day_key,"signal":signal,"selected":selected}

st.markdown("### Today's decision")
left,right = st.columns([1.2,1])
with left:
    color = "#34d399" if signal["side"] == "BUY CE" else "#fb7185" if signal["side"] == "BUY PE" else "#fbbf24"
    st.markdown(f'<div class="panel"><div class="muted">ORION DECISION • {now.strftime("%H:%M:%S IST")}</div><div class="signal" style="color:{color}">{signal["side"]}</div></div>', unsafe_allow_html=True)
    st.write(signal["reason"])
    if selected:
        st.success(f"Best contract: NIFTY {selected['strike']} {selected['type']} | Expiry {selected['expiry']}")
        st.write(f"Premium ₹{selected['ltp']:.2f} · Delta {selected['delta']} · Spread {selected['spread_pct']}% · Volume {selected['volume']:,} · OI {selected['oi']:,}")
with right:
    st.markdown('<div class="panel"><b>Signal rules</b><br><br>• One fixed decision at 09:16<br>• CE or PE directional bias always shown when valid market data exists<br>• Contract selected only when liquidity/spread filters pass<br>• No SL/target displayed<br>• No new entry after 09:45<br>• Manual execution only</div>', unsafe_allow_html=True)

st.markdown("### Morning intelligence")
t1,t2,t3,t4,t5 = st.tabs(["Market data","News analysis","Option chain","System health","Backtesting"])
with t1:
    q = spot_quote
    o = q.get("ohlc") or {}
    x,y,z = st.columns(3)
    x.metric("NIFTY LTP", f"{q.get('last_price',0):,.2f}" if q else "Unavailable")
    y.metric("Day open", f"{o.get('open',0):,.2f}" if o else "Unavailable")
    z.metric("Previous close", f"{q.get('prev_close_price',0):,.2f}" if q.get("prev_close_price") else "Unavailable")
    st.caption(f"Opening candles received: {len(candles)} (1-minute)")
    if market_error:
        st.error(market_error)
with t2:
    st.metric("Headline sentiment", news["sentiment"])
    x,y = st.columns(2)
    x.metric("Positive keyword hits", news["positive_hits"])
    y.metric("Negative keyword hits", news["negative_hits"])
    for item in news["items"][:12]:
        st.markdown(f"**{item['title']}**")
        st.caption(f"{item['source']} · {item['published']}")
        if item["link"]:
            st.markdown(f"[Open article]({item['link']})")
with t3:
    st.write(f"Option-chain rows: {len(chain)}")
    if chain:
        rows = []
        for row in chain:
            for label,key in (("CE","call_options"),("PE","put_options")):
                opt = row.get(key) or {}
                md = opt.get("market_data") or {}
                gr = opt.get("option_greeks") or {}
                rows.append({"Strike":row.get("strike_price"),"Type":label,"LTP":md.get("ltp"),"Volume":md.get("volume"),"OI":md.get("oi"),"Delta":gr.get("delta"),"IV":gr.get("iv")})
        st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)
    else:
        st.info("Option chain unavailable.")
with t4:
    st.write("Upstox WebSocket: " + ("Connected" if feed_state["connected"] else "Disconnected / starting"))
    st.write("Last WebSocket tick: " + str(feed_state["last_tick_at"] or "Not received yet"))
    if feed_state["last_error"]:
        st.error(feed_state["last_error"])
    st.write("Upstox REST quotes: " + ("Connected" if spot_quote else "Unavailable"))
    st.write("Upstox 1m candles: " + ("Connected" if candles else "Unavailable"))
    st.write("Option chain: " + ("Connected" if chain else "Unavailable"))
    st.write("News RSS: " + ("Connected" if news["available"] else "Unavailable"))
    st.write("Timezone: IST | Research 09:00–09:10 | Decision 09:16 | Entry cutoff 09:45")

st.caption("The first-pass directional score is a heuristic, not a trained or backtested 30-minute prediction model. No orders are placed. A signal without a displayed SL/target still requires independent risk control.")

with t5:
    st.markdown("### Historical 30-minute prediction replay")
    st.caption("Select a trading date. Prediction uses archived news from the previous calendar day only; selected-day NIFTY prices are used afterward only to check the 09:15–09:45 result.")
    selected_date=st.date_input("Select historical date",value=(now.date()-timedelta(days=1) if (now.date()-timedelta(days=1)).weekday()<5 else now.date()-timedelta(days=3)),min_value=now.date()-timedelta(days=29),max_value=now.date()-timedelta(days=1),key="orion-backtest-date")
    if st.button("Run 30-minute backtest",key="run-orion-backtest",type="primary"):
        try:
            previous_news=load_previous_day_news(selected_date)
            hist_candles=load_backtest_day(token,selected_date)
            result=backtest_30m(hist_candles,previous_news)
            st.session_state["orion_backtest_result"]={"date":selected_date.isoformat(),"result":result}
        except Exception as exc:
            st.session_state["orion_backtest_result"]={"date":selected_date.isoformat(),"result":{"available":False,"reason":str(exc)}}
    saved_test=st.session_state.get("orion_backtest_result")
    if saved_test:
        st.caption("Tested date: "+saved_test["date"])
        result=saved_test["result"]
        if result.get("available"):
            p,q,r,s=st.columns(4)
            p.metric("Prediction",result["side"])
            q.metric("Direction",result["direction"])
            r.metric("30-min move",f'{result["change_pct"]:+.3f}%')
            s.metric("Selected-day accuracy",f'{result["accuracy"]:.0f}%')
            st.write(f'Previous-day news: {result["news_date"]} | Articles: {result["news_count"]} | Positive hits: {result["positive_hits"]} | Negative hits: {result["negative_hits"]}')
            st.write(f'Entry reference: NIFTY {result["entry_price"]} at {result["signal_time"]} IST')
            st.write(f'Outcome reference: NIFTY {result["exit_price"]} at {result["exit_time"]} IST')
            if result["result"]=="CORRECT":
                st.success("Prediction CORRECT")
            else:
                st.error("Prediction WRONG")
            st.caption(result["reason"])
            with st.expander("Previous-day news headlines used for prediction"):
                for item in result["news_items"]:
                    st.markdown(f'**{item["title"]}**')
                    st.caption(item["source"] + " · " + item["published"])
                    if item["url"]:
                        st.markdown(f'[Open source article]({item["url"]})')
        else:
            st.warning(result.get("reason","Historical data unavailable."))
    st.info("Prediction input: previous calendar day's archived news headlines only. Selected-day NIFTY 5-minute prices are used only to measure the actual 09:15–09:45 move. One date gives 0% or 100%; run multiple dates for meaningful accuracy. Headlines are a limited proxy, not full article analysis.")
