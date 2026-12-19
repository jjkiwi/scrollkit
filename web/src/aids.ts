import type { Annotations, GuideLine, Pin, LineModelJson } from "./api";
import { mmToImagePx, nearestAid, parallelLines, polylineToGuides, scaleBar } from "./aidsmath";
import type { Tool } from "./brush";
import type { Viewer } from "./viewer";

export interface AidParams { letter: string; heightMm: number; spacingMm: number; count: number; visible: boolean; }

const COLOR = "rgba(0,220,255,0.95)";
const PIN = "rgba(255,210,0,0.95)";
const PLACE = "rgba(255,90,40,0.95)";
let seq = 0;
const newId = () => `${Date.now().toString(36)}${(seq++).toString(36)}`;

/**
 * Reading aids drawn over the scan: a letter template at real size under the cursor (tool "letter"),
 * pinned templates, text guide lines (tool "line") and a scale bar. Shift+click deletes the nearest aid.
 */
export class Aids {
  tool: Tool = "pan";
  spaceHeld = false;
  voxelUm: number | null = null;
  params: AidParams = { letter: "Τ", heightMm: 2.5, spacingMm: 4.6, count: 8, visible: true };
  doc: Annotations = { stamps: [], lines: [], pins: [] };
  /** Detected text lines, drawn as shaded bands when `shadeBands` is on. */
  bands: LineModelJson | null = null;
  shadeBands = true;
  private ctx: CanvasRenderingContext2D;
  private cursor: [number, number] | null = null;
  private drag: { from: [number, number]; to: [number, number] } | null = null;

  constructor(
    private el: HTMLElement,
    private canvas: HTMLCanvasElement,
    private viewer: Viewer,
    private onChange: (doc: Annotations) => Promise<void>,
    private layer: () => number,
    private offset: () => number | null = () => null,
  ) {
    this.ctx = canvas.getContext("2d")!;
    new ResizeObserver(() => this.resize()).observe(el);
    el.addEventListener("pointerdown", (e) => this.down(e), true);
    el.addEventListener("pointermove", (e) => this.move(e), true);
    window.addEventListener("pointerup", (e) => this.up(e), true);
    el.addEventListener("pointerleave", () => { this.cursor = null; this.draw(); });
    viewer.osd.addHandler("update-viewport", () => this.draw());
  }

  private active(): boolean { return (this.tool === "letter" || this.tool === "line" || this.tool === "pin") && !this.spaceHeld; }

  private resize(): void {
    this.canvas.width = this.el.clientWidth;
    this.canvas.height = this.el.clientHeight;
    this.draw();
  }

  private local(e: PointerEvent): [number, number] {
    const r = this.el.getBoundingClientRect();
    return [e.clientX - r.left, e.clientY - r.top];
  }

  setDoc(doc: Annotations, voxelUm: number | null): void {
    // keep every other field (auto_notink…): a later save must not silently reset it
    this.doc = { ...doc, stamps: doc.stamps ?? [], lines: doc.lines ?? [], pins: doc.pins ?? [] };
    this.voxelUm = voxelUm;
    this.draw();
  }

  private commit(): void { this.draw(); this.onChange(this.doc).catch(() => undefined); }

  private down(e: PointerEvent): void {
    if (e.button !== 0 || !this.active()) return;
    e.stopPropagation();
    e.preventDefault();
    const p = this.local(e);
    if (e.shiftKey) { this.deleteNear(p); return; }
    if (this.tool === "line") this.drag = { from: p, to: p };
    else if (this.tool === "pin") this.place(p);
    else this.pin(p);
  }

  private move(e: PointerEvent): void {
    const p = this.local(e);
    if (this.drag) { e.stopPropagation(); e.preventDefault(); this.drag.to = p; }
    this.cursor = this.active() ? p : null;
    this.draw();
  }

  private up(e: PointerEvent): void {
    if (!this.drag) return;
    e.stopPropagation();
    const { from, to } = this.drag;
    this.drag = null;
    if (Math.hypot(to[0] - from[0], to[1] - from[1]) < 6) { this.draw(); return; }
    const [x0, y0] = this.viewer.toImage(...from), [x1, y1] = this.viewer.toImage(...to);
    this.doc.lines.push({ id: newId(), x0, y0, x1, y1 });
    this.commit();
  }

  private pin(p: [number, number]): void {
    if (!this.voxelUm) return;
    const [x, y] = this.viewer.toImage(...p);
    const { letter, heightMm } = this.params;
    this.doc.stamps.push({ id: newId(), x, y, letter, height_mm: heightMm, note: `${letter}?` });
    this.commit();
  }

  private place(p: [number, number]): void {
    const [x, y] = this.viewer.toImage(...p);
    const n = this.doc.pins.length + 1;
    const note = window.prompt(`Note for place #${n} (layer ${this.layer()}):`, "");
    if (note === null) return;
    const off = this.offset();
    this.doc.pins.push({ id: newId(), x, y, layer: this.layer(), note: note.slice(0, 80), ...(off === null ? {} : { offset: off }) });
    this.commit();
  }

  private deleteNear(p: [number, number]): void {
    const [x, y] = this.viewer.toImage(...p);
    const id = nearestAid(this.doc, x, y, 12 * this.viewer.imagePxPerScreenPx());
    if (!id) return;
    this.doc = {
      stamps: this.doc.stamps.filter((s) => s.id !== id),
      lines: this.doc.lines.filter((l) => l.id !== id),
      pins: this.doc.pins.filter((q) => q.id !== id),
    };
    this.commit();
  }

  /** Repeats the most recently drawn line at the set spacing. Returns false if there is no line. */
  repeatLastLine(): boolean {
    const last = this.doc.lines[this.doc.lines.length - 1];
    if (!last || !this.voxelUm) return false;
    const spacing = mmToImagePx(this.params.spacingMm, this.voxelUm);
    this.doc.lines.push(...parallelLines(last, spacing, this.params.count, newId));
    this.commit();
    return true;
  }

  /** Removes templates and guide lines; place pins are kept. */
  clearAll(): void { this.doc = { ...this.doc, stamps: [], lines: [] }; this.commit(); }

  /** Adds detected text lines as guide lines (one segment per polyline step). */
  addGuides(polylines: [number, number][][]): void {
    for (const p of polylines) this.doc.lines.push(...polylineToGuides(p, newId));
    this.commit();
  }

  setAutoNotink(on: boolean): void { this.doc.auto_notink = on; this.commit(); }

  // ---------- drawing ----------
  draw(): void {
    const c = this.ctx;
    c.clearRect(0, 0, this.canvas.width, this.canvas.height);
    if (!this.voxelUm || !this.viewer.ready()) return;
    const k = this.viewer.imagePxPerScreenPx();
    if (this.params.visible) {
      if (this.bands && this.shadeBands) this.shade(this.bands, k);
      for (const l of this.doc.lines) this.line(l);
      for (const s of this.doc.stamps) {
        const [sx, sy] = this.viewer.toScreen(s.x, s.y);
        this.glyph(s.letter, sx, sy, mmToImagePx(s.height_mm, this.voxelUm) / k, PIN, s.note);
      }
    }
    this.doc.pins.forEach((p, i) => this.marker(p, i + 1));
    if (this.drag) {
      c.strokeStyle = COLOR; c.lineWidth = 1.5; c.setLineDash([6, 4]);
      c.beginPath(); c.moveTo(...this.drag.from); c.lineTo(...this.drag.to); c.stroke(); c.setLineDash([]);
    } else if (this.cursor && this.tool === "letter") {
      this.glyph(this.params.letter, this.cursor[0], this.cursor[1], mmToImagePx(this.params.heightMm, this.voxelUm) / k, COLOR, "", true);
    }
    this.bar(k);
  }

  private shade(m: LineModelJson, k: number): void {
    const c = this.ctx;
    c.save();
    c.strokeStyle = "rgba(80, 140, 230, 0.16)";
    c.lineWidth = Math.max(2, (2 * m.half) / k);
    c.lineCap = "butt"; c.lineJoin = "round";
    for (const line of m.lines) {
      c.beginPath();
      line.forEach(([x, y], i) => { const [sx, sy] = this.viewer.toScreen(x, y); if (i) c.lineTo(sx, sy); else c.moveTo(sx, sy); });
      c.stroke();
    }
    c.restore();
  }

  /** Map-pin marker; pins seen on another layer are drawn faded. */
  private marker(p: Pin, n: number): void {
    const c = this.ctx;
    const [x, y] = this.viewer.toScreen(p.x, p.y);
    c.globalAlpha = p.layer === this.layer() ? 1 : 0.5;
    c.fillStyle = PLACE; c.strokeStyle = "#000"; c.lineWidth = 1;
    c.beginPath(); c.moveTo(x, y); c.lineTo(x - 7, y - 14); c.arc(x, y - 18, 8, Math.PI * 0.8, Math.PI * 0.2); c.closePath();
    c.fill(); c.stroke();
    c.font = "bold 12px system-ui, sans-serif";
    const label = `#${n} L${p.layer}${p.note ? " " + p.note : ""}`;
    c.fillStyle = "rgba(0,0,0,0.6)"; c.fillRect(x + 10, y - 31, c.measureText(label).width + 8, 17);
    c.fillStyle = "#fff"; c.fillText(label, x + 14, y - 18);
    c.globalAlpha = 1;
  }

  private line(l: GuideLine): void {
    const c = this.ctx;
    c.strokeStyle = COLOR; c.lineWidth = 1.5;
    c.beginPath(); c.moveTo(...this.viewer.toScreen(l.x0, l.y0)); c.lineTo(...this.viewer.toScreen(l.x1, l.y1)); c.stroke();
  }

  /** Letter outline whose cap height is `h` screen px, centred on (x, y). */
  private glyph(letter: string, x: number, y: number, h: number, color: string, note: string, guides = false): void {
    if (h < 4) return;
    const c = this.ctx;
    c.font = `100px "Times New Roman", serif`;
    const m = c.measureText(letter);
    const size = (100 * h) / Math.max(m.actualBoundingBoxAscent, 1);
    c.font = `${size}px "Times New Roman", serif`;
    const w = c.measureText(letter).width;
    const top = y - h / 2, base = y + h / 2;
    c.lineWidth = Math.max(1, h / 60);
    c.strokeStyle = color;
    c.fillStyle = color.replace("0.95", "0.12");
    c.fillText(letter, x - w / 2, base);
    c.strokeText(letter, x - w / 2, base);
    if (guides) { // cap line and baseline, three letter widths each side
      c.lineWidth = 1; c.setLineDash([4, 4]);
      c.beginPath();
      c.moveTo(x - 3.5 * w, top); c.lineTo(x + 3.5 * w, top);
      c.moveTo(x - 3.5 * w, base); c.lineTo(x + 3.5 * w, base);
      c.stroke(); c.setLineDash([]);
    }
    if (note) {
      c.font = "12px system-ui, sans-serif"; c.fillStyle = color;
      c.fillText(note, x - w / 2, top - 4);
    }
  }

  private bar(k: number): void {
    if (!this.voxelUm) return;
    const { mm, screenPx } = scaleBar(k, this.voxelUm);
    const c = this.ctx, x = 16, y = this.canvas.height - 20;
    c.fillStyle = "rgba(0,0,0,0.55)";
    c.fillRect(x - 6, y - 22, screenPx + 12, 30);
    c.strokeStyle = "#fff"; c.lineWidth = 2;
    c.beginPath(); c.moveTo(x, y - 5); c.lineTo(x, y); c.lineTo(x + screenPx, y); c.lineTo(x + screenPx, y - 5); c.stroke();
    c.fillStyle = "#fff"; c.font = "12px system-ui, sans-serif";
    c.fillText(`${mm} mm`, x, y - 9);
  }
}
