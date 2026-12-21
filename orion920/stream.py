import threading
from datetime import datetime, timezone

class UpstoxLiveFeed:
    """Background Upstox V3 streamer. No order APIs are used."""
    def __init__(self, access_token):
        self.access_token=access_token
        self.streamer=None
        self.thread=None
        self.lock=threading.Lock()
        self.connected=False
        self.last_tick_at=None
        self.last_message=None
        self.last_error=None

    def start(self):
        if self.thread and self.thread.is_alive():
            return
        self.thread=threading.Thread(target=self._run,name="orion-upstox-feed",daemon=True)
        self.thread.start()

    def _run(self):
        try:
            import upstox_client
            config=upstox_client.Configuration()
            config.access_token=self.access_token
            api=upstox_client.ApiClient(config)
            self.streamer=upstox_client.MarketDataStreamerV3(
                api,["NSE_INDEX|Nifty 50","NSE_INDEX|India VIX"],"full"
            )
            self.streamer.auto_reconnect(True,5,20)
            self.streamer.on("open",self._on_open)
            self.streamer.on("message",self._on_message)
            self.streamer.on("error",self._on_error)
            self.streamer.on("close",self._on_close)
            self.streamer.connect()
        except Exception as exc:
            with self.lock:
                self.connected=False
                self.last_error=str(exc)

    def _on_open(self,*args):
        with self.lock:
            self.connected=True
            self.last_error=None

    def _on_message(self,message,*args):
        with self.lock:
            self.last_message=message
            self.last_tick_at=datetime.now(timezone.utc).isoformat()
            self.connected=True

    def _on_error(self,error,*args):
        with self.lock:
            self.last_error=str(error)
            self.connected=False

    def _on_close(self,*args):
        with self.lock:
            self.connected=False

    def subscribe(self,instrument_keys,mode="full"):
        if self.streamer and self.connected and instrument_keys:
            try:
                self.streamer.subscribe(instrument_keys,mode)
            except Exception as exc:
                with self.lock:
                    self.last_error=str(exc)

    def snapshot(self):
        with self.lock:
            return {"connected":self.connected,"last_tick_at":self.last_tick_at,"last_error":self.last_error,"last_message":self.last_message}
