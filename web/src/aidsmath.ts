import type { Annotations, GuideLine } from "./api";

/** Millimetres to level-0 image pixels for a scan with the given voxel size. */
export const mmToImagePx = (mm: number, voxelUm: number): number => (mm * 1000) / voxelUm;

/** Voxel size (um) from a surface volume name such as "7.91um-53keV-volume-...", or null. */
export function voxelFromName(name: string): number | null {
  const m = /^([0-9]+(?:\.[0-9]+)?)um(?:-|$)/.exec(name);
  return m ? parseFloat(m[1]) : null;
}

/** Copies of `line` shifted along its normal by ±k·spacing, k = 1..count. */
export function parallelLines(line: GuideLine, spacingPx: number, count: number, newId: () => string): GuideLine[] {
  const dx = line.x1 - line.x0, dy = line.y1 - line.y0;
  const len = Math.hypot(dx, dy);
  if (len === 0 || spacingPx <= 0) return [];
  const nx = -dy / len, ny = dx / len;
  const out: GuideLine[] = [];
  for (let k = 1; k <= count; k++) {
    for (const s of [k, -k]) {
      const ox = nx * s * spacingPx, oy = ny * s * spacingPx;
      out.push({ id: newId(), x0: line.x0 + ox, y0: line.y0 + oy, x1: line.x1 + ox, y1: line.y1 + oy });
    }
  }
  return out;
}

const NICE_MM = [0.02, 0.05, 0.1, 0.2, 0.5, 1, 2, 5, 10, 20, 50, 100];

/** Longest round length (mm) whose bar is at most 180 screen px. */
export function scaleBar(imagePxPerScreenPx: number, voxelUm: number): { mm: number; screenPx: number } {
  const px = (mm: number) => mmToImagePx(mm, voxelUm) / imagePxPerScreenPx;
  let best = NICE_MM[0];
  for (const mm of NICE_MM) if (px(mm) <= 180) best = mm;
  return { mm: best, screenPx: px(best) };
}

function distToSegment(px: number, py: number, l: GuideLine): number {
  const dx = l.x1 - l.x0, dy = l.y1 - l.y0;
  const len2 = dx * dx + dy * dy;
  if (len2 === 0) return Math.hypot(px - l.x0, py - l.y0);
  const t = ((px - l.x0) * dx + (py - l.y0) * dy) / len2;
  if (t < 0 || t > 1) return Infinity;
  return Math.abs((px - l.x0) * dy - (py - l.y0) * dx) / Math.sqrt(len2);
}

/** Id of the stamp or line closest to (x, y) within maxDist image px, or null. */
export function nearestAid(doc: Annotations, x: number, y: number, maxDist: number): string | null {
  let best: string | null = null, bestD = maxDist;
  for (const s of doc.stamps) {
    const d = Math.hypot(x - s.x, y - s.y);
    if (d <= bestD) { best = s.id; bestD = d; }
  }
  for (const p of doc.pins ?? []) {
    const d = Math.hypot(x - p.x, y - p.y);
    if (d <= bestD) { best = p.id; bestD = d; }
  }
  for (const l of doc.lines) {
    const d = distToSegment(x, y, l);
    if (d <= bestD) { best = l.id; bestD = d; }
  }
  return best;
}

/** A detected text line (polyline in image px) as consecutive guide-line segments. */
export function polylineToGuides(points: [number, number][], newId: () => string): GuideLine[] {
  const out: GuideLine[] = [];
  for (let i = 1; i < points.length; i++) {
    const [x0, y0] = points[i - 1], [x1, y1] = points[i];
    out.push({ id: newId(), x0, y0, x1, y1 });
  }
  return out;
}
