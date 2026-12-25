/* Auto-reconnecting WebSocket client for /ws/live */
class LiveSocket {
  constructor(onMessage, onStatus) {
    this.onMessage = onMessage;
    this.onStatus = onStatus;
    this.ws = null;
    this.connect();
  }

  connect() {
    const proto = location.protocol === "https:" ? "wss:" : "ws:";
    const url = `${proto}//${location.host}/ws/live`;
    this.ws = new WebSocket(url);

    this.ws.onopen = () => {
      this.onStatus(true);
      this._ping = setInterval(() => {
        if (this.ws && this.ws.readyState === WebSocket.OPEN) {
          this.ws.send("ping");
        }
      }, 15000);
    };

    this.ws.onmessage = (event) => {
      try {
        const msg = JSON.parse(event.data);
        this.onMessage(msg);
      } catch (e) {
        console.warn("Invalid WS JSON", e);
      }
    };

    this.ws.onclose = () => {
      this.onStatus(false);
      if (this._ping) clearInterval(this._ping);
      setTimeout(() => this.connect(), 2500);
    };

    this.ws.onerror = () => {
      this.ws.close();
    };
  }
}
