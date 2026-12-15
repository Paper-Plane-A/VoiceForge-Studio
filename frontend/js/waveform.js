/* Pure Offline Web Audio API + Canvas 2D Acoustic Waveform Renderer */

window.VoiceForgeWave = {
  _ctx: null,
  _renders: new WeakMap(),

  _getAudioContext() {
    if (!this._ctx) {
      const AC = window.AudioContext || window.webkitAudioContext;
      if (AC) this._ctx = new AC();
    }
    return this._ctx;
  },

  async render(canvasOrId, source) {
    const canvas = typeof canvasOrId === "string" ? document.getElementById(canvasOrId) : canvasOrId;
    if (!canvas || !source) return;
    try {
      this._renders.get(canvas)?.abort();
      const controller = new AbortController();
      this._renders.set(canvas, controller);
      const limit = 32 * 1024 * 1024;
      canvas.width = canvas.width;
      let arrayBuf;
      if (source instanceof Blob) {
        if (source.size > limit) return;
        arrayBuf = await source.arrayBuffer();
      } else if (typeof source === "string") {
        const resp = await fetch(source, {signal: controller.signal});
        if (!resp.ok || Number(resp.headers.get("content-length")) > limit) {
          controller.abort();
          return;
        }
        arrayBuf = await resp.arrayBuffer();
      } else {
        return;
      }

      if (controller.signal.aborted || arrayBuf.byteLength > limit) return;
      const ac = this._getAudioContext();
      if (!ac) return;
      const audioBuf = await ac.decodeAudioData(arrayBuf);
      if (controller.signal.aborted) return;
      const ch = audioBuf.getChannelData(0);
      if (!ch || ch.length === 0) return;

      const dpr = Math.min(2, window.devicePixelRatio || 1);
      const cssW = Math.max(240, canvas.clientWidth || (canvas.parentElement ? canvas.parentElement.clientWidth - 16 : 480));
      const cssH = Math.max(36, canvas.clientHeight || 44);
      canvas.width = Math.round(cssW * dpr);
      canvas.height = Math.round(cssH * dpr);

      const g = canvas.getContext("2d");
      if (!g) return;
      g.setTransform(dpr, 0, 0, dpr, 0, 0);
      g.clearRect(0, 0, cssW, cssH);

      const bars = Math.max(48, Math.min(110, Math.floor(cssW / 6)));
      const step = Math.max(1, Math.floor(ch.length / bars));
      const peaks = [];
      let maxPeak = 0.01;
      for (let i = 0; i < bars; i++) {
        const start = i * step;
        const end = Math.min(ch.length, start + step);
        let peak = 0;
        const stride = Math.max(1, Math.floor((end - start) / 64));
        for (let j = start; j < end; j += stride) {
          const v = Math.abs(ch[j]);
          if (v > peak) peak = v;
        }
        peaks.push(peak);
        if (peak > maxPeak) maxPeak = peak;
      }

      const grad = g.createLinearGradient(0, 0, cssW, 0);
      grad.addColorStop(0, "#5e8bff");
      grad.addColorStop(0.55, "#38bdf8");
      grad.addColorStop(1, "#34d399");
      g.fillStyle = grad;

      const slotW = cssW / bars;
      const barW = Math.max(2, Math.min(4.5, slotW * 0.56));
      const midY = cssH / 2;

      for (let i = 0; i < bars; i++) {
        const norm = Math.pow(peaks[i] / maxPeak, 0.78);
        const h = Math.max(3, norm * (cssH - 6));
        const x = i * slotW + (slotW - barW) / 2;
        const y = midY - h / 2;
        const r = Math.min(barW / 2, h / 2);
        if (typeof g.roundRect === "function") {
          g.beginPath();
          g.roundRect(x, y, barW, h, r);
          g.fill();
        } else {
          g.fillRect(x, y, barW, h);
        }
      }
    } catch (_) {
      // Best-effort decorative waveform: never disrupt audio playback
    }
  },
};
