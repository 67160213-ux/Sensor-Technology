/* Lightweight Canvas EEG Waveform Renderer */
class EEGChart {
  constructor(canvasId, maxPoints = 512) {
    this.canvas = document.getElementById(canvasId);
    this.ctx = this.canvas ? this.canvas.getContext("2d") : null;
    this.maxPoints = maxPoints;
    this.raw = [];
    this.filtered = [];
  }

  pushSamples(samples) {
    for (const s of samples) {
      this.raw.push(s.raw_eeg);
      this.filtered.push(s.filtered_eeg);
    }
    if (this.raw.length > this.maxPoints) {
      this.raw = this.raw.slice(-this.maxPoints);
      this.filtered = this.filtered.slice(-this.maxPoints);
    }
    this.draw();
  }

  draw() {
    if (!this.ctx || !this.canvas) return;
    const { width: w, height: h } = this.canvas;
    const ctx = this.ctx;
    ctx.clearRect(0, 0, w, h);

    // Center baseline grid
    ctx.strokeStyle = "#1e293b";
    ctx.lineWidth = 1;
    ctx.beginPath();
    ctx.moveTo(0, h / 2);
    ctx.lineTo(w, h / 2);
    ctx.stroke();

    this._drawTrace(this.raw, "#64748b", 1.1);
    this._drawTrace(this.filtered, "#10b981", 1.6);
  }

  _drawTrace(arr, color, lineWidth) {
    if (arr.length < 2) return;
    const { width: w, height: h } = this.canvas;
    const ctx = this.ctx;
    let maxAbs = 50;
    for (const v of arr) {
      if (Math.abs(v) > maxAbs) maxAbs = Math.abs(v);
    }
    const scale = (h * 0.42) / maxAbs;
    const mid = h / 2;

    ctx.strokeStyle = color;
    ctx.lineWidth = lineWidth;
    ctx.beginPath();
    arr.forEach((val, idx) => {
      const x = (idx / (this.maxPoints - 1)) * w;
      const y = mid - val * scale;
      if (idx === 0) ctx.moveTo(x, y);
      else ctx.lineTo(x, y);
    });
    ctx.stroke();
  }
}
