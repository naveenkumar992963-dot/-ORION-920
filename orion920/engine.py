from datetime import datetime, time
from zoneinfo import ZoneInfo

IST=ZoneInfo('Asia/Kolkata')
RESEARCH_START=time(9,0)
RESEARCH_END=time(9,10)
SIGNAL_TIME=time(9,16)
ENTRY_CUTOFF=time(9,45)

def build_signal(now=None):
    """Fail closed until validated live market/news/option data is connected."""
    now=(now or datetime.now(IST)).astimezone(IST)
    t=now.time()
    if t < RESEARCH_START:
        reason='Research window opens at 09:00 AM IST.'
    elif t < SIGNAL_TIME:
        reason='Collecting the morning data set and completing analysis. Signal is locked until 09:16.'
    elif t > ENTRY_CUTOFF:
        reason='Fresh-entry window is closed for today.'
    else:
        reason='Validated Upstox live data, news feed and option-chain snapshot are not connected. No signal will be fabricated.'
    return {'status':'WAITING','side':'NO TRADE','option':None,'reason':reason}
