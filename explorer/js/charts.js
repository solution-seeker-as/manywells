/*
  Copyright (C) 2024 Solution Seeker AS
  Licensed under the PolyForm Noncommercial License 1.0.0 (see LICENSE).
  Commercial use requires a license from Solution Seeker AS.

  A small canvas chart: lines, markers, reference lines, a waterfall and a heat map, with a hover read-out.
*/
(function () {
  'use strict';
  const MWT = window.MWT;

  const COLORS = {
    axis: 'rgba(148,163,184,0.55)',
    grid: 'rgba(148,163,184,0.10)',
    text: '#94a3b8',
    strong: '#e2e8f0',
  };

  function ticks(lo, hi, target = 5) {
    const step = MWT.niceStep((hi - lo) / target);
    const out = [];
    for (let v = Math.ceil(lo / step - 1e-9) * step; v <= hi + 1e-9 * step; v += step) out.push(+v.toFixed(10));
    return { values: out, step };
  }

  function tickLabel(v, step) {
    const dec = Math.max(0, -Math.floor(Math.log10(step) + 1e-9));
    return v.toLocaleString('en-US', { minimumFractionDigits: dec, maximumFractionDigits: dec });
  }

  class Chart {
    constructor(canvas) {
      this.canvas = canvas;
      this.ctx = canvas.getContext('2d');
      this.spec = null;
      this.mouse = null;
      this.onHover = null;
      const ro = new ResizeObserver(() => this.draw());
      ro.observe(canvas.parentElement);
      canvas.addEventListener('mousemove', (e) => {
        const r = canvas.getBoundingClientRect();
        this.mouse = { x: e.clientX - r.left, y: e.clientY - r.top };
        this.draw();
      });
      canvas.addEventListener('mouseleave', () => {
        this.mouse = null;
        this.draw();
        if (this.onHover) this.onHover(null);
      });
    }

    set(spec) {
      this.spec = spec;
      this.draw();
    }

    // Data to pixels
    sx(v) {
      const { x } = this.spec;
      const t = x.log ? (Math.log10(v) - Math.log10(x.min)) / (Math.log10(x.max) - Math.log10(x.min))
        : (v - x.min) / (x.max - x.min);
      return this.box.x0 + t * (this.box.x1 - this.box.x0);
    }

    sy(v) {
      const { y } = this.spec;
      let t = y.log ? (Math.log10(v) - Math.log10(y.min)) / (Math.log10(y.max) - Math.log10(y.min))
        : (v - y.min) / (y.max - y.min);
      if (y.invert) t = 1 - t;
      return this.box.y1 - t * (this.box.y1 - this.box.y0);
    }

    ix(px) {
      const { x } = this.spec;
      const t = (px - this.box.x0) / (this.box.x1 - this.box.x0);
      if (x.log) return 10 ** (Math.log10(x.min) + t * (Math.log10(x.max) - Math.log10(x.min)));
      return x.min + t * (x.max - x.min);
    }

    iy(py) {
      const { y } = this.spec;
      let t = (this.box.y1 - py) / (this.box.y1 - this.box.y0);
      if (y.invert) t = 1 - t;
      if (y.log) return 10 ** (Math.log10(y.min) + t * (Math.log10(y.max) - Math.log10(y.min)));
      return y.min + t * (y.max - y.min);
    }

    draw() {
      const c = this.canvas;
      const dpr = window.devicePixelRatio || 1;
      const w = c.parentElement.clientWidth;
      const h = c.parentElement.clientHeight;
      if (c.width !== Math.round(w * dpr) || c.height !== Math.round(h * dpr)) {
        c.width = Math.round(w * dpr);
        c.height = Math.round(h * dpr);
      }
      const ctx = this.ctx;
      ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
      ctx.clearRect(0, 0, w, h);
      const spec = this.spec;
      if (!spec) return;
      ctx.font = '11px ui-sans-serif, system-ui, sans-serif';
      if (spec.type === 'waterfall') return this.drawWaterfall(spec, w, h);
      this.box = { x0: 50, x1: w - 10, y0: 10, y1: h - 34 };
      this.drawAxes(spec, w, h);
      ctx.save();
      ctx.beginPath();
      ctx.rect(this.box.x0, this.box.y0, this.box.x1 - this.box.x0, this.box.y1 - this.box.y0);
      ctx.clip();
      if (spec.heatmap) this.drawHeatmap(spec.heatmap);
      for (const b of spec.bands || []) this.drawBand(b);
      for (const l of spec.hlines || []) this.drawRef(l, 'h');
      for (const l of spec.vlines || []) this.drawRef(l, 'v');
      for (const s of spec.series || []) this.drawSeries(s);
      for (const m of spec.markers || []) this.drawMarker(m);
      ctx.restore();
      for (const m of spec.markers || []) if (m.label) this.drawMarkerLabel(m);
      if (spec.legend) this.drawLegend(spec.legend);
      this.drawHover(spec);
    }

    drawAxes(spec) {
      const ctx = this.ctx;
      const { x0, x1, y0, y1 } = this.box;
      const xt = spec.x.log ? this.logTicks(spec.x) : ticks(spec.x.min, spec.x.max, spec.x.ticks || 5);
      const yt = spec.y.log ? this.logTicks(spec.y) : ticks(spec.y.min, spec.y.max, spec.y.ticks || 5);
      ctx.strokeStyle = COLORS.grid;
      ctx.lineWidth = 1;
      ctx.fillStyle = COLORS.text;
      ctx.textAlign = 'center';
      ctx.textBaseline = 'top';
      for (const v of xt.values) {
        const px = Math.round(this.sx(v)) + 0.5;
        ctx.beginPath();
        ctx.moveTo(px, y0);
        ctx.lineTo(px, y1);
        ctx.stroke();
        ctx.fillText(xt.label ? xt.label(v) : tickLabel(v, xt.step), px, y1 + 4);
      }
      ctx.textAlign = 'right';
      ctx.textBaseline = 'middle';
      for (const v of yt.values) {
        const py = Math.round(this.sy(v)) + 0.5;
        ctx.beginPath();
        ctx.moveTo(x0, py);
        ctx.lineTo(x1, py);
        ctx.stroke();
        ctx.fillText(yt.label ? yt.label(v) : tickLabel(v, yt.step), x0 - 5, py);
      }
      ctx.strokeStyle = COLORS.axis;
      ctx.beginPath();
      ctx.moveTo(x0 + 0.5, y0);
      ctx.lineTo(x0 + 0.5, y1 + 0.5);
      ctx.lineTo(x1, y1 + 0.5);
      ctx.stroke();
      ctx.fillStyle = COLORS.text;
      ctx.textAlign = 'center';
      ctx.textBaseline = 'bottom';
      ctx.fillText(spec.x.label, (x0 + x1) / 2, y1 + 32);
      ctx.save();
      ctx.translate(12, (y0 + y1) / 2);
      ctx.rotate(-Math.PI / 2);
      ctx.textBaseline = 'middle';
      ctx.fillText(spec.y.label, 0, 0);
      ctx.restore();
    }

    logTicks(ax) {
      const values = [];
      for (let e = Math.ceil(Math.log10(ax.min)); e <= Math.floor(Math.log10(ax.max)); e++) values.push(10 ** e);
      return { values, step: 1, label: (v) => (v >= 1 ? String(v) : String(+v.toPrecision(1))) };
    }

    drawSeries(s) {
      const ctx = this.ctx;
      ctx.strokeStyle = s.color;
      ctx.lineWidth = s.width || 2;
      ctx.globalAlpha = s.alpha ?? 1;
      ctx.setLineDash(s.dash || []);
      ctx.beginPath();
      let pen = false;
      for (let k = 0; k < s.x.length; k++) {
        const xv = s.x[k];
        const yv = s.y[k];
        if (xv === null || yv === null || Number.isNaN(xv) || Number.isNaN(yv)) {
          pen = false;
          continue;
        }
        const px = this.sx(xv);
        const py = this.sy(yv);
        if (pen) ctx.lineTo(px, py);
        else ctx.moveTo(px, py);
        pen = true;
      }
      ctx.stroke();
      if (s.dots) {
        ctx.fillStyle = s.color;
        for (let k = 0; k < s.x.length; k++) {
          if (s.x[k] === null || s.y[k] === null) continue;
          ctx.beginPath();
          ctx.arc(this.sx(s.x[k]), this.sy(s.y[k]), s.dots, 0, 2 * Math.PI);
          ctx.fill();
        }
      }
      ctx.setLineDash([]);
      ctx.globalAlpha = 1;
    }

    drawMarker(m) {
      const ctx = this.ctx;
      const px = this.sx(m.x);
      const py = this.sy(m.y);
      const r = m.r || 5;
      ctx.beginPath();
      if (m.shape === 'triangle') {
        ctx.moveTo(px, py - r * 1.2);
        ctx.lineTo(px + r, py + r * 0.8);
        ctx.lineTo(px - r, py + r * 0.8);
        ctx.closePath();
      } else {
        ctx.arc(px, py, r, 0, 2 * Math.PI);
      }
      if (m.hollow) {
        ctx.fillStyle = '#0b1220';
        ctx.fill();
        ctx.lineWidth = 2;
        ctx.strokeStyle = m.color;
        ctx.stroke();
      } else {
        ctx.fillStyle = m.color;
        ctx.fill();
        ctx.lineWidth = 1.5;
        ctx.strokeStyle = '#0b1220';
        ctx.stroke();
      }
      if (m.ring) {
        ctx.beginPath();
        ctx.arc(px, py, r + 4, 0, 2 * Math.PI);
        ctx.strokeStyle = m.color;
        ctx.globalAlpha = 0.5;
        ctx.lineWidth = 1.5;
        ctx.stroke();
        ctx.globalAlpha = 1;
      }
    }

    drawMarkerLabel(m) {
      const ctx = this.ctx;
      const px = this.sx(m.x);
      const py = this.sy(m.y);
      ctx.font = '11px ui-sans-serif, system-ui, sans-serif';
      ctx.fillStyle = m.labelColor || m.color;
      ctx.textBaseline = 'bottom';
      const right = px < (this.box.x0 + this.box.x1) / 2;
      ctx.textAlign = right ? 'left' : 'right';
      ctx.fillText(m.label, px + (right ? 9 : -9), py - 6);
    }

    drawRef(l, dir) {
      const ctx = this.ctx;
      ctx.strokeStyle = l.color || COLORS.axis;
      ctx.setLineDash(l.dash || [4, 4]);
      ctx.lineWidth = 1;
      ctx.beginPath();
      if (dir === 'h') {
        const py = Math.round(this.sy(l.v)) + 0.5;
        ctx.moveTo(this.box.x0, py);
        ctx.lineTo(this.box.x1, py);
      } else {
        const px = Math.round(this.sx(l.v)) + 0.5;
        ctx.moveTo(px, this.box.y0);
        ctx.lineTo(px, this.box.y1);
      }
      ctx.stroke();
      ctx.setLineDash([]);
      if (l.label) {
        ctx.fillStyle = l.color || COLORS.text;
        ctx.textAlign = 'right';
        ctx.textBaseline = 'bottom';
        if (dir === 'h') ctx.fillText(l.label, this.box.x1 - 4, this.sy(l.v) - 2);
        else {
          ctx.save();
          ctx.translate(this.sx(l.v) - 3, this.box.y0 + 4);
          ctx.rotate(-Math.PI / 2);
          ctx.fillText(l.label, 0, 0);
          ctx.restore();
        }
      }
    }

    drawBand(b) {
      const ctx = this.ctx;
      ctx.fillStyle = b.color;
      const ya = this.sy(b.y0);
      const yb = this.sy(b.y1);
      ctx.fillRect(this.box.x0, Math.min(ya, yb), this.box.x1 - this.box.x0, Math.abs(yb - ya));
    }

    drawHeatmap(hm) {
      // hm.canvas holds one pixel per cell; drawn over [x0, x1] x [y0, y1] in data units
      const ctx = this.ctx;
      const xa = this.sx(hm.x0);
      const xb = this.sx(hm.x1);
      const ya = this.sy(hm.y1);
      const yb = this.sy(hm.y0);
      ctx.imageSmoothingEnabled = false;
      ctx.globalAlpha = hm.alpha ?? 0.8;
      ctx.drawImage(hm.canvas, xa, ya, xb - xa, yb - ya);
      ctx.globalAlpha = 1;
    }

    drawLegend(items) {
      const ctx = this.ctx;
      ctx.font = '11px ui-sans-serif, system-ui, sans-serif';
      ctx.textBaseline = 'middle';
      ctx.textAlign = 'left';
      let x = this.box.x0 + 8;
      let y = this.box.y0 + 9;
      for (const it of items) {
        const tw = ctx.measureText(it.label).width;
        if (x + tw + 24 > this.box.x1) {
          x = this.box.x0 + 8;
          y += 15;
        }
        ctx.fillStyle = 'rgba(2,6,23,0.65)';
        ctx.fillRect(x - 3, y - 7, tw + 26, 14);
        ctx.strokeStyle = it.color;
        ctx.fillStyle = it.color;
        ctx.lineWidth = 2;
        ctx.setLineDash(it.dash || []);
        ctx.beginPath();
        if (it.box) ctx.fillRect(x, y - 4, 12, 8);
        else {
          ctx.moveTo(x, y);
          ctx.lineTo(x + 14, y);
          ctx.stroke();
        }
        ctx.setLineDash([]);
        ctx.fillStyle = COLORS.strong;
        ctx.fillText(it.label, x + 18, y);
        x += tw + 34;
      }
    }

    drawHover(spec) {
      if (!this.mouse || !spec.hover) return;
      const { x, y } = this.mouse;
      if (x < this.box.x0 || x > this.box.x1 || y < this.box.y0 || y > this.box.y1) {
        if (this.onHover) this.onHover(null);
        return;
      }
      const hit = spec.hover(this.ix(x), this.iy(y), this);
      if (this.onHover) this.onHover(hit);
      if (!hit) return;
      const ctx = this.ctx;
      const px = this.sx(hit.x);
      const py = this.sy(hit.y);
      ctx.strokeStyle = 'rgba(226,232,240,0.35)';
      ctx.setLineDash([3, 3]);
      ctx.beginPath();
      ctx.moveTo(px, this.box.y0);
      ctx.lineTo(px, this.box.y1);
      ctx.moveTo(this.box.x0, py);
      ctx.lineTo(this.box.x1, py);
      ctx.stroke();
      ctx.setLineDash([]);
      ctx.beginPath();
      ctx.arc(px, py, 4, 0, 2 * Math.PI);
      ctx.fillStyle = '#fde68a';
      ctx.fill();
      const lines = hit.text.split('\n');
      ctx.font = '11px ui-sans-serif, system-ui, sans-serif';
      const tw = Math.max(...lines.map((s) => ctx.measureText(s).width)) + 12;
      const th = lines.length * 14 + 6;
      let bx = px + 10;
      let by = py - th - 6;
      if (bx + tw > this.box.x1) bx = px - tw - 10;
      if (by < this.box.y0) by = py + 8;
      ctx.fillStyle = 'rgba(2,6,23,0.9)';
      ctx.strokeStyle = 'rgba(148,163,184,0.35)';
      ctx.fillRect(bx, by, tw, th);
      ctx.strokeRect(bx + 0.5, by + 0.5, tw, th);
      ctx.fillStyle = COLORS.strong;
      ctx.textAlign = 'left';
      ctx.textBaseline = 'top';
      lines.forEach((s, k) => ctx.fillText(s, bx + 6, by + 4 + k * 14));
    }

    // Bars from a start value down through each drop to an end value
    drawWaterfall(spec, w, h) {
      const ctx = this.ctx;
      this.box = { x0: 44, x1: w - 8, y0: 14, y1: h - 40 };
      const { x0, x1, y0, y1 } = this.box;
      const top = spec.max;
      const sy = (v) => y1 - (v / top) * (y1 - y0);
      const yt = ticks(0, top, 5);
      ctx.strokeStyle = COLORS.grid;
      ctx.fillStyle = COLORS.text;
      ctx.textAlign = 'right';
      ctx.textBaseline = 'middle';
      for (const v of yt.values) {
        const py = Math.round(sy(v)) + 0.5;
        ctx.beginPath();
        ctx.moveTo(x0, py);
        ctx.lineTo(x1, py);
        ctx.stroke();
        ctx.fillText(tickLabel(v, yt.step), x0 - 5, py);
      }
      ctx.save();
      ctx.translate(11, (y0 + y1) / 2);
      ctx.rotate(-Math.PI / 2);
      ctx.textAlign = 'center';
      ctx.fillText('Pressure (bar)', 0, 0);
      ctx.restore();
      const n = spec.bars.length;
      const slot = (x1 - x0) / n;
      const bw = Math.min(46, slot * 0.66);
      let level = 0;
      spec.bars.forEach((b, k) => {
        let a;
        let z;
        if (b.kind === 'total') {
          a = 0;
          z = b.value;
          level = b.value;
        } else {
          a = level - b.value;
          z = level;
          level = a;
        }
        const cx = x0 + slot * (k + 0.5);
        ctx.fillStyle = b.color;
        ctx.globalAlpha = b.kind === 'total' ? 0.55 : 0.9;
        const ya = sy(z);
        const yb = sy(a);
        ctx.fillRect(cx - bw / 2, ya, bw, Math.max(1, yb - ya));
        ctx.globalAlpha = 1;
        if (k < n - 1) {
          ctx.strokeStyle = 'rgba(148,163,184,0.4)';
          ctx.setLineDash([2, 3]);
          ctx.beginPath();
          ctx.moveTo(cx + bw / 2, sy(level));
          ctx.lineTo(cx + slot - bw / 2, sy(level));
          ctx.stroke();
          ctx.setLineDash([]);
        }
        ctx.fillStyle = COLORS.strong;
        ctx.textAlign = 'center';
        ctx.textBaseline = 'bottom';
        ctx.fillText(b.kind === 'total' ? MWT.fmt(b.value, 0) : `−${MWT.fmt(b.value, b.value < 10 ? 1 : 0)}`, cx, ya - 2);
        ctx.fillStyle = COLORS.text;
        ctx.textBaseline = 'top';
        const words = b.label.split(' ');
        words.forEach((s, j) => ctx.fillText(s, cx, y1 + 4 + j * 12));
      });
    }
  }

  // A heat map's pixels from a label grid and a colour per label
  function labelCanvas(labels, colors) {
    const ny = labels.length;
    const nx = labels[0].length;
    const c = document.createElement('canvas');
    c.width = nx;
    c.height = ny;
    const ctx = c.getContext('2d');
    const img = ctx.createImageData(nx, ny);
    for (let j = 0; j < ny; j++) {
      for (let i = 0; i < nx; i++) {
        const rgb = colors[labels[j][i]];
        const o = 4 * ((ny - 1 - j) * nx + i); // Row 0 is the lowest velocity: draw it at the bottom
        img.data[o] = rgb[0];
        img.data[o + 1] = rgb[1];
        img.data[o + 2] = rgb[2];
        img.data[o + 3] = 255;
      }
    }
    ctx.putImageData(img, 0, 0);
    return c;
  }

  MWT.Chart = Chart;
  MWT.labelCanvas = labelCanvas;
})();
