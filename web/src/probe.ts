/** Depth probe: brightness through the segment's layers and, when available, along the normal in the 3D scan. */
export interface DeepProfile { offsets: number[]; values: (number | null)[]; }
export interface ProbeResult { x: number; y: number; layers: (number | null)[]; deep: DeepProfile | null; deep_reason: string | null; }
type Pt = [number, number] | null;
export interface Geometry { layers: Pt[]; deep: Pt[]; x0: number; x1: number; w: number; }

/** Offset 0 of the 3D read is the mesh surface = the middle layer of the surface volume (16 of 33). */
export const midLayer = (depth: number): number => Math.floor(depth / 2);

/** Chart coordinates: x in "layer units" (offset k drawn at the middle layer + k), y scaled to the min..max of all values. */
export function profileGeometry(layers: (number | null)[], deep: DeepProfile | null, w: number, h: number): Geometry {
  const MID = midLayer(layers.length);
  const x0 = deep ? Math.min(0, MID + Math.min(...deep.offsets)) : 0;
  const x1 = deep ? Math.max(layers.length - 1, MID + Math.max(...deep.offsets)) : layers.length - 1;
  const vals = [...layers, ...(deep?.values ?? [])].filter((v): v is number => v !== null);
  const lo = vals.length ? Math.min(...vals) : 0, hi = vals.length ? Math.max(...vals) : 1;
  const px = (u: number) => ((u - x0) / Math.max(x1 - x0, 1)) * w;
  const py = (v: number) => h - 4 - ((v - lo) / Math.max(hi - lo, 1e-6)) * (h - 8);
  return {
    layers: layers.map((v, i) => (v === null ? null : [px(i), py(v)])),
    deep: deep ? deep.values.map((v, i) => (v === null ? null : [px(MID + deep.offsets[i]), py(v)])) : [],
    x0, x1, w,
  };
}

/** Chart x (px) -> nearest layer index (may be outside 0..32 for the 3D part: then it is middle + offset). */
export function layerAtX(x: number, g: Geometry): number {
  return Math.round(g.x0 + (x / g.w) * (g.x1 - g.x0));
}

export function drawProbe(c: HTMLCanvasElement, r: ProbeResult, current: number): Geometry {
  const ctx = c.getContext("2d")!;
  const g = profileGeometry(r.layers, r.deep, c.width, c.height);
  ctx.clearRect(0, 0, c.width, c.height);
  const band = (u: number) => ((u - g.x0) / Math.max(g.x1 - g.x0, 1)) * c.width;
  ctx.fillStyle = "rgba(255,255,255,0.06)";                       // the 33 surface layers
  ctx.fillRect(band(0), 0, band(r.layers.length - 1) - band(0), c.height);
  const line = (pts: Pt[], color: string, width: number) => {
    ctx.strokeStyle = color; ctx.lineWidth = width; ctx.beginPath();
    let pen = false;
    for (const p of pts) { if (!p) { pen = false; continue; } if (pen) ctx.lineTo(p[0], p[1]); else ctx.moveTo(p[0], p[1]); pen = true; }
    ctx.stroke();
  };
  line(g.deep, "#5fb0ff", 1.5);
  line(g.layers, "#ffd23f", 2);
  ctx.strokeStyle = "#ff4d6d"; ctx.lineWidth = 1;
  ctx.beginPath(); ctx.moveTo(band(current), 0); ctx.lineTo(band(current), c.height); ctx.stroke();
  return g;
}
