import streamlit as st
from datetime import datetime
from zoneinfo import ZoneInfo
from orion920.engine import build_signal

IST = ZoneInfo('Asia/Kolkata')
st.set_page_config(page_title='ORION-920 | Signal Desk', page_icon='⚡', layout='wide')
st.markdown('''<style>.stApp{background:radial-gradient(circle at 10% 0%,#172554,#080d1c 48%,#050914);color:#edf2ff}.block-container{padding-top:1.2rem;max-width:1450px}[data-testid=stMetric]{background:linear-gradient(135deg,#1e3a8a,#0f172a);border:1px solid #334779;padding:16px;border-radius:16px}.hero{background:linear-gradient(110deg,#172554,#312e81,#0f766e);border:1px solid #40538d;padding:24px;border-radius:22px;margin-bottom:18px}.panel{background:#0f172a;border:1px solid #26365f;border-radius:18px;padding:18px}.muted{color:#94a3b8;font-size:.88rem}.signal{font-size:2rem;font-weight:850}</style>''',unsafe_allow_html=True)
now=datetime.now(IST)
st.markdown('<div class="hero"><h1>⚡ ORION-920 SIGNAL DESK</h1><p>NIFTY 50 • OPTIONS • Morning intelligence • Manual execution</p></div>',unsafe_allow_html=True)
a,b,c,d=st.columns(4)
a.metric('IST CLOCK',now.strftime('%I:%M:%S %p'))
b.metric('RESEARCH','09:00–09:10')
c.metric('FIXED SIGNAL','09:16 AM')
d.metric('ENTRY CUTOFF','09:45 AM')
s=build_signal(now)
left,right=st.columns([1.2,1])
with left:
 st.markdown('<div class="panel">',unsafe_allow_html=True)
 st.markdown('<div class="muted">TODAY\'S DECISION</div>',unsafe_allow_html=True)
 st.markdown('<div class="signal" style="color:#fbbf24">NO TRADE</div>',unsafe_allow_html=True)
 st.write(s['reason'])
 st.markdown('</div>',unsafe_allow_html=True)
with right:
 st.markdown('<div class="panel"><b>Signal rules</b><br><br>• One decision at 09:16<br>• Best CE / PE strike selection<br>• No SL/target displayed<br>• No new entry after 09:45<br>• Manual execution only</div>',unsafe_allow_html=True)
st.markdown('### Morning intelligence')
t1,t2,t3,t4=st.tabs(['Market data','News analysis','Option selector','System health'])
with t1:
 x,y,z=st.columns(3);x.metric('Global cues','Awaiting feed');y.metric('Previous session','Awaiting feed');z.metric('Pre-market','Awaiting feed')
 st.info('Live market feed is not connected yet. No fabricated prices are shown.')
with t2:
 st.write('RBI, macro releases, government policy, global risk events and major market-moving headlines.')
 st.warning('News provider is not connected yet.')
with t3:
 st.write('Strike ranking will compare ATM distance, delta, spread, volume, open interest, IV and premium.')
 st.info('No option contract is recommended until a fresh, validated option-chain snapshot is available.')
with t4:
 st.write('Timezone: IST | Execution: Manual | Research: 09:00–09:10 | Signal: 09:16 | Entry cutoff: 09:45')
st.caption('Forecasts are uncertain. A signal without a displayed stop-loss or target still requires independent risk control.')
