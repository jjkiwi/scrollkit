import type { LabelClass } from "./api";
import type { Viewer } from "./viewer";

export type Tool = "pan" | LabelClass | "letter" | "line" | "pin" | "probe";
const PREVIEW: Record<LabelClass, string> = {
  ink: "rgba(255,0,60,0.55)", notink: "rgba(0,120,255,0.5)", erase: "rgba(255,255,255,0.35)",
};

/**
 * Left-drag paints with the active tool; holding Space (or the pan tool) lets OpenSeadragon pan.
 * Points are sent in level-0 image pixels when the button is released.
 */
export class Brush {
  tool: Tool = "pan";
  sizePx = 12; // brush diameter on screen
  spaceHeld = false;
  private pts: [number, number][] = [];
  private screen: [number, number][] = [];
  private drawing = false;
  private ctx: CanvasRenderingContext2D;

  constructor(
    private el: HTMLElement,
    private canvas: HTMLCanvasElement,
    private viewer: Viewer,
    private onStroke: (cls: LabelClass, radius: number, pts: [number, number][]) => Promise<void>,
    private blocked: () => string | null = () => null,
    private onBlocked: (why: string) => void = () => {},
  ) {
    this.ctx = canvas.getContext("2d")!;
    new ResizeObserver(() => this.resize()).observe(el);
    el.addEventListener("pointerdown", (e) => this.down(e), true);
    el.addEventListener("pointermove", (e) => this.move(e), true);
    window.addEventListener("pointerup", (e) => this.up(e), true);
    el.addEventListener("pointerleave", () => { if (!this.drawing) this.clear(); });
  }

  private active(): boolean { return this.tool in PREVIEW && !this.spaceHeld; }

  private resize(): void {
    this.canvas.width = this.el.clientWidth;
    this.canvas.height = this.el.clientHeight;
  }

  private local(e: PointerEvent): [number, number] {
    const r = this.el.getBoundingClientRect();
    return [e.clientX - r.left, e.clientY - r.top];
  }

  private down(e: PointerEvent): void {
    if (e.button !== 0 || !this.active()) return;
    const why = this.blocked();
    if (why) { e.stopPropagation(); e.preventDefault(); this.onBlocked(why); return; }   // no surprise pan either
    e.stopPropagation();
    e.preventDefault();
    this.drawing = true;
    this.pts = [];
    this.screen = [];
    this.add(e);
  }

  private move(e: PointerEvent): void {
    if (this.drawing) {
      e.stopPropagation();
      e.preventDefault();
      this.add(e);
    } else if (this.active()) {
      this.cursor(this.local(e));
    }
  }

  private async up(e: PointerEvent): Promise<void> {
    if (!this.drawing) return;
    e.stopPropagation();
    this.drawing = false;
    const pts = this.pts;
    const radius = Math.max((this.sizePx / 2) * this.viewer.imagePxPerScreenPx(), 0.5);
    this.pts = [];
    try {
      await this.onStroke(this.tool as LabelClass, radius, pts);
    } finally {
      this.clear();
    }
  }

  private add(e: PointerEvent): void {
    const [x, y] = this.local(e);
    this.screen.push([x, y]);
    this.pts.push(this.viewer.toImage(x, y));
    this.paintPreview();
  }

  private paintPreview(): void {
    const c = this.ctx;
    c.clearRect(0, 0, this.canvas.width, this.canvas.height);
    c.strokeStyle = PREVIEW[this.tool as LabelClass];
    c.fillStyle = c.strokeStyle;
    c.lineWidth = this.sizePx;
    c.lineCap = c.lineJoin = "round";
    c.beginPath();
    this.screen.forEach(([x, y], i) => (i ? c.lineTo(x, y) : c.moveTo(x, y)));
    if (this.screen.length === 1) c.arc(this.screen[0][0], this.screen[0][1], this.sizePx / 2, 0, Math.PI * 2);
    this.screen.length === 1 ? c.fill() : c.stroke();
  }

  private cursor([x, y]: [number, number]): void {
    const c = this.ctx;
    c.clearRect(0, 0, this.canvas.width, this.canvas.height);
    c.strokeStyle = "rgba(255,255,255,0.8)";
    c.lineWidth = 1;
    c.beginPath();
    c.arc(x, y, this.sizePx / 2, 0, Math.PI * 2);
    c.stroke();
  }

  clear(): void { this.ctx.clearRect(0, 0, this.canvas.width, this.canvas.height); }
}
