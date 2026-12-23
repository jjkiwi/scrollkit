export interface VolumeInfo { name: string; path: string; levels: [number, number, number][]; depth: number; voxel_um: number | null; source?: string | null; comparable?: string[]; deep?: boolean; deep_reason?: string | null; }
export interface PredictionInfo { name: string; path: string; volume_hint: string | null; }
export interface SegmentInfo { scroll: string; segment: string; volumes: VolumeInfo[]; predictions: PredictionInfo[]; meshes: string[]; virtual_predictions?: string[]; }
export type LabelClass = "ink" | "notink" | "erase";
export interface Stamp { id: string; x: number; y: number; letter: string; height_mm: number; note: string; }
export interface GuideLine { id: string; x0: number; y0: number; x1: number; y1: number; }
export interface Pin { id: string; x: number; y: number; layer: number; note: string; offset?: number | null; }
export interface Annotations { stamps: Stamp[]; lines: GuideLine[]; pins: Pin[]; auto_notink?: boolean; }
/** One tab's changes: items added (or replaced, by id) and ids deleted; fields left out stay as they are. */
export interface AnnotationsEdit { stamps?: Stamp[]; lines?: GuideLine[]; pins?: Pin[]; delete?: string[]; auto_notink?: boolean; }
/** Text lines found from prediction density; all values in level-0 image px. */
export interface LineModelJson { period: number; half: number; scale: number; lines: [number, number][][]; }
export type BBox = [number, number, number, number] | null;

export class HttpError extends Error {
  constructor(readonly status: number, message: string) { super(message); }
}

async function json<T>(r: Response): Promise<T> {
  if (!r.ok) {
    let msg = `${r.status} ${r.statusText}`;
    try { msg = (await r.json()).detail ?? msg; } catch { /* not json */ }
    throw new HttpError(r.status, msg);
  }
  return r.json() as Promise<T>;
}

const enc = encodeURIComponent;
export const api = {
  scrolls: () => fetch("api/scrolls").then((r) => json<string[]>(r)),
  segments: (s: string) => fetch(`api/scrolls/${enc(s)}/segments`).then((r) => json<string[]>(r)),
  segment: (s: string, g: string) => fetch(`api/segments/${enc(s)}/${enc(g)}`).then((r) => json<SegmentInfo>(r)),
  cache: () => fetch("api/cache").then((r) => json<{ used_bytes: number; limit_bytes: number }>(r)),
  stroke: (base: string, cls: LabelClass, radius: number, points: [number, number][], layer: number) =>
    fetch(`api/labels/${base}/stroke`, {
      method: "POST", headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ cls, radius, points, layer }),
    }).then((r) => json<{ stroke_id: number; bbox: BBox }>(r)),
  undo: (base: string) => fetch(`api/labels/${base}/undo`, { method: "POST" }).then((r) => json<{ bbox: BBox }>(r)),
  probe: (base: string, x: number, y: number) =>
    fetch(`api/probe/${base}?x=${x.toFixed(1)}&y=${y.toFixed(1)}&r=2`).then((r) => json<import("./probe").ProbeResult>(r)),
  textlines: (base: string) => fetch(`api/textlines/${base}`).then((r) => json<LineModelJson>(r)),
  runs: (base: string) => fetch(`api/runs/${base}`).then((r) => json<{ runs: import("./model").RunSummary[] }>(r)),
  driveStatus: () => fetch("api/drive/status").then((r) => json<import("./model").DriveStatus>(r)),
  annotations: (base: string) => fetch(`api/annotations/${base}`).then((r) => json<Annotations>(r)),
  editAnnotations: (base: string, edit: AnnotationsEdit) =>
    fetch(`api/annotations/${base}`, {
      method: "PATCH", headers: { "Content-Type": "application/json" }, body: JSON.stringify(edit),
    }).then((r) => json<Annotations>(r)),
  exportLabels: (base: string, format: "official" | "png") =>
    fetch(`api/labels/${base}/export`, {
      method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify({ format }),
    }).then((r) => json<{ path: string; note?: string }>(r)),
  export3d: (base: string, below: number, above: number) =>
    fetch(`api/labels/${base}/export3d`, {
      method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify({ below, above }),
    }).then((r) => json<{ path: string; voxels: { ink: number; notink: number } }>(r)),
};

/** "scroll/segment/volume" path part, URL-encoded. */
export const segBase = (s: string, g: string, v: string) => `${enc(s)}/${enc(g)}/${enc(v)}`;
