// The preview: one page, the scan left of a divider and the packed page right of it.

const PAPER = '#fdfdfc';

function canvas_of(width, height) {
  const canvas = document.createElement('canvas');
  canvas.width = width, canvas.height = height;
  return canvas;
}

// The picture at full, half, quarter ... size, so that small views stay smooth.
function sizes_of(source, width, height) {
  const out = [];
  for (let w = width, h = height, from = source; ; w = Math.ceil(w / 2), h = Math.ceil(h / 2)) {
    const canvas = canvas_of(w, h), pen = canvas.getContext('2d');
    if (!out.length) pen.fillStyle = PAPER, pen.fillRect(0, 0, w, h);
    pen.drawImage(from, 0, 0, w, h);
    out.push(from = canvas);
    if (Math.max(w, h) < 700) return out;
  }
}

export class Viewer {
  constructor(canvas, changed) {
    this.canvas = canvas, this.changed = changed;
    this.split = .5, this.near = false, this.x = this.y = .5; // the point of the page in the middle
    this.before = this.after = null, this.boxes = [];
    new ResizeObserver(() => this.draw()).observe(canvas);
    this.listen();
  }

  // Pictures to show, either may be missing.
  show(before, after) {
    const size = after ?? before;
    if (!size) return;
    this.width = size.width, this.height = size.height;
    this.before = before && sizes_of(before, this.width, this.height), this.after = after && sizes_of(after, this.width, this.height);
    this.draw();
  }

  mark(boxes) { this.boxes = boxes, this.draw(); }

  zoom(near, x = .5, y = .3) { this.near = near, this.x = x, this.y = y, this.draw(), this.changed(); }

  get divided() { return this.before && this.after; }

  place() { // of the page on the canvas, in its pixels
    const dpr = devicePixelRatio || 1, W = this.canvas.clientWidth * dpr, H = this.canvas.clientHeight * dpr, gap = 18 * dpr, foot = this.near ? 0 : 52 * dpr; // for the buttons
    const fit = Math.min((W - 2 * gap) / this.width, (H - 2 * gap - 52 * dpr) / this.height);
    const scale = this.near ? Math.max(fit * 2.5, Math.min(dpr, fit * 6)) : fit, w = this.width * scale, h = this.height * scale;
    const along = (room, size, at) => size + 2 * gap <= room ? (room - size) / 2 : Math.min(gap, Math.max(room - gap - size, room / 2 - at * size));
    return { W, H, dpr, scale, w, h, left: along(W, w, this.x), top: along(H - foot, h, this.y) };
  }

  draw() {
    cancelAnimationFrame(this.frame);
    this.frame = requestAnimationFrame(() => this.paint());
  }

  paint() {
    if (!this.width || !this.canvas.clientWidth) return;
    const { W, H, dpr, scale, w, h, left, top } = this.place(), { canvas } = this, pen = canvas.getContext('2d'), style = getComputedStyle(canvas), red = style.color;
    if (canvas.width !== Math.round(W) || canvas.height !== Math.round(H)) canvas.width = Math.round(W), canvas.height = Math.round(H);
    pen.clearRect(0, 0, W, H);
    pen.save(), pen.shadowColor = '#0003', pen.shadowBlur = 24 * dpr, pen.shadowOffsetY = 6 * dpr, pen.fillStyle = PAPER, pen.fillRect(left, top, w, h), pen.restore();
    const at = this.divided ? left + this.split * w : this.after ? left : left + w;
    const side = (sizes, from, to) => {
      if (!sizes || to <= from) return;
      let k = 0;
      while (k + 1 < sizes.length && scale * 2 ** (k + 1) <= 1) ++k;
      pen.save(), pen.beginPath(), pen.rect(from, top, to - from, h), pen.clip();
      pen.imageSmoothingEnabled = scale < 3, pen.imageSmoothingQuality = 'high';
      pen.drawImage(sizes[k], left, top, w, h), pen.restore();
    };
    side(this.before, left, at), side(this.after, at, left + w);
    if (this.boxes.length) {
      pen.fillStyle = red, pen.globalCompositeOperation = 'multiply', pen.globalAlpha = .45;
      const more = 4 / scale;
      for (const b of this.boxes) pen.fillRect(left + (b.left - more) * scale, top + (b.top - more) * scale, (b.width + 2 * more) * scale, (b.height + 2 * more) * scale);
      pen.globalAlpha = 1, pen.globalCompositeOperation = 'source-over';
    }
    if (this.divided) {
      const y = Math.min(Math.max(H / 2, top + 30 * dpr), top + h - 30 * dpr), r = 17 * dpr;
      pen.fillStyle = red, pen.fillRect(at - dpr, Math.max(top, 0), 2 * dpr, Math.min(h, H));
      pen.beginPath(), pen.arc(at, y, r, 0, 7), pen.fill();
      pen.strokeStyle = style.caretColor, pen.lineWidth = 2 * dpr, pen.lineCap = pen.lineJoin = 'round', pen.beginPath();
      for (const s of [-1, 1]) pen.moveTo(at + s * 5 * dpr, y - 5 * dpr), pen.lineTo(at + s * 10 * dpr, y), pen.lineTo(at + s * 5 * dpr, y + 5 * dpr);
      pen.stroke();
      this.canvas.setAttribute('aria-valuenow', Math.round(this.split * 100));
    }
  }

  listen() {
    const { canvas } = this;
    let start = null;
    const spot = e => {
      const box = canvas.getBoundingClientRect(), p = this.place();
      return { ...p, x: (e.clientX - box.left) * p.dpr, y: (e.clientY - box.top) * p.dpr };
    };
    const divide = p => { this.split = Math.min(1, Math.max(0, (p.x - p.left) / p.w)), this.draw(); };
    canvas.addEventListener('pointerdown', e => {
      if (!this.width || e.button) return;
      const p = spot(e);
      canvas.setPointerCapture(e.pointerId);
      const on_line = this.divided && Math.abs(p.x - p.left - this.split * p.w) < 24 * p.dpr;
      start = { ...p, moved: false, pan: this.near && !on_line, on_line };
    });
    canvas.addEventListener('pointermove', e => {
      if (!start) return;
      const p = spot(e);
      if (Math.hypot(p.x - start.x, p.y - start.y) > 4 * p.dpr) start.moved = true;
      if (!start.moved) return;
      if (start.pan) {
        const middle = (room, size, at) => Math.min(1, Math.max(0, (room / 2 - at) / size));
        this.x = middle(p.W, p.w, start.left + p.x - start.x), this.y = middle(p.H, p.h, start.top + p.y - start.y), this.draw();
      } else if (this.divided) divide(p);
    });
    canvas.addEventListener('pointerup', e => {
      if (start && !start.moved && !start.on_line) {
        const p = spot(e);
        this.zoom(!this.near, Math.min(1, Math.max(0, (p.x - p.left) / p.w)), Math.min(1, Math.max(0, (p.y - p.top) / p.h)));
      }
      start = null;
    });
    canvas.addEventListener('pointercancel', () => { start = null; });
    canvas.addEventListener('wheel', e => {
      if (!this.near || e.ctrlKey) return;
      const p = this.place(), { x, y } = this;
      this.x = Math.min(1, Math.max(0, x + e.deltaX * p.dpr / p.w)), this.y = Math.min(1, Math.max(0, y + e.deltaY * p.dpr / p.h));
      if (this.x !== x || this.y !== y) e.preventDefault(), this.draw();
    }, { passive: false });
    canvas.addEventListener('keydown', e => {
      const by = { ArrowLeft: -.05, ArrowRight: .05 }[e.key];
      if (by && this.divided) e.preventDefault(), this.split = Math.min(1, Math.max(0, this.split + by)), this.draw();
      if (e.key === 'Enter' || e.key === ' ') e.preventDefault(), this.zoom(!this.near);
    });
  }
}
