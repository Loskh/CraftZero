/* Self-contained ACT OverlayPlugin bridge supporting CEF, WebSocket, and standalone modes. */
(function (global) {
  "use strict";

  const listeners = new Map();
  let ws = null;
  let wsQueue = [];
  let wsReady = false;
  let wsSeq = 0;
  const wsPending = new Map();
  let cefQueue = [];
  let cefReady = false;
  let started = false;
  let mode = "standalone";
  let reconnectTimer = null;

  const wsMatch = /[?&]OVERLAY_WS=([^&]+)/.exec(global.location.href || "");
  const wsUrl = wsMatch ? decodeURIComponent(wsMatch[1]) : null;

  function dispatch(event) {
    if (!event || !event.type) return;
    const list = listeners.get(event.type);
    if (!list) return;
    for (const fn of list) {
      try {
        fn(event);
      } catch (err) {
        console.error("[OverlayBridge] listener error:", err);
      }
    }
  }

  function flushWs() {
    while (wsReady && wsQueue.length > 0) {
      const msg = wsQueue.shift();
      ws.send(JSON.stringify(msg));
    }
  }

  function connectWs() {
    if (!wsUrl) return;
    mode = "ws";
    try {
      ws = new WebSocket(wsUrl);
    } catch (err) {
      console.error("[OverlayBridge] WebSocket init error:", err);
      scheduleReconnect();
      return;
    }

    ws.addEventListener("open", () => {
      wsReady = true;
      flushWs();
      if (started && listeners.size > 0) {
        sendRaw({ call: "subscribe", events: Array.from(listeners.keys()) });
      }
    });

    ws.addEventListener("message", (ev) => {
      let data;
      try {
        data = JSON.parse(ev.data);
      } catch {
        return;
      }
      if (data && data.rseq !== undefined && wsPending.has(data.rseq)) {
        const resolve = wsPending.get(data.rseq);
        wsPending.delete(data.rseq);
        resolve(data);
        return;
      }
      dispatch(data);
    });

    ws.addEventListener("close", () => {
      wsReady = false;
      for (const resolve of wsPending.values()) {
        resolve(null);
      }
      wsPending.clear();
      scheduleReconnect();
    });

    ws.addEventListener("error", () => {
      // Close handler handles reconnection.
    });
  }

  function scheduleReconnect() {
    if (reconnectTimer) return;
    reconnectTimer = setTimeout(() => {
      reconnectTimer = null;
      connectWs();
    }, 1000);
  }

  function initCef() {
    if (global.OverlayPluginApi && global.OverlayPluginApi.ready) {
      mode = "cef";
      cefReady = true;
      global.__OverlayCallback = dispatch;
      while (cefQueue.length > 0) {
        const [msg, cb] = cefQueue.shift();
        global.OverlayPluginApi.callHandler(JSON.stringify(msg), cb);
      }
      return;
    }
    if (global.OverlayPluginApi) {
      mode = "cef";
      setTimeout(initCef, 300);
    }
  }

  function sendRaw(msg, cb) {
    if (wsUrl) {
      if (wsReady && ws) {
        ws.send(JSON.stringify(msg));
      } else {
        wsQueue.push(msg);
      }
      return;
    }
    if (cefReady && global.OverlayPluginApi) {
      global.OverlayPluginApi.callHandler(JSON.stringify(msg), cb);
    } else if (mode === "cef") {
      cefQueue.push([msg, cb]);
    } else if (cb) {
      cb(null);
    }
  }

  if (wsUrl) {
    connectWs();
  } else {
    initCef();
  }

  global.OverlayBridge = {
    getMode() {
      return mode;
    },
    isAvailable() {
      return mode === "ws" ? wsReady : mode === "cef" && cefReady;
    },
    addListener(eventName, fn) {
      if (!listeners.has(eventName)) {
        listeners.set(eventName, []);
      }
      listeners.get(eventName).push(fn);
    },
    removeListener(eventName, fn) {
      const list = listeners.get(eventName);
      if (!list) return;
      const idx = list.indexOf(fn);
      if (idx >= 0) list.splice(idx, 1);
    },
    call(payload) {
      return new Promise((resolve) => {
        if (wsUrl) {
          if (!wsReady) {
            resolve(null);
            return;
          }
          const seq = wsSeq++;
          const msg = Object.assign({}, payload, { rseq: seq });
          const timer = setTimeout(() => {
            if (wsPending.has(seq)) {
              wsPending.delete(seq);
              resolve(null);
            }
          }, 1500);
          wsPending.set(seq, (resp) => {
            clearTimeout(timer);
            resolve(resp);
          });
          sendRaw(msg);
          return;
        }
        if (mode !== "cef") {
          resolve(null);
          return;
        }
        sendRaw(payload, (raw) => {
          if (raw === null || raw === undefined) {
            resolve(null);
            return;
          }
          try {
            resolve(typeof raw === "string" ? JSON.parse(raw) : raw);
          } catch {
            resolve(null);
          }
        });
      });
    },
    start() {
      started = true;
      const events = Array.from(listeners.keys());
      if (events.length === 0) return;
      if (wsUrl || mode === "cef") {
        sendRaw({ call: "subscribe", events });
      }
    },
  };
})(window);
