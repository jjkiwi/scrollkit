import { resultStillCurrent } from "./stale";
import { paintBlockReason, strokeLayer } from "./deepview";
import { drawProbe, layerAtX, type Geometry, type ProbeResult } from "./probe";
import "./style.css";
import { api, HttpError, segBase, type Annotations, type SegmentInfo, type VolumeInfo } from "./api";
import { Aids } from "./aids";
import { AidStore } from "./aidstore";
import { voxelFromName } from "./aidsmath";
import { Brush } from "./brush";
import { Panel } from "./panel";
import { Viewer } from "./viewer";
import { syncText, type RunSummary } from "./model";

const DEFAULT = { s: "PHerc0172", g: "20250917143559-w062_20250917143559205_flatboi" };
const $ = <T extends HTMLElement>(id: string) => document.getElementById(id) as T;
const status = (t: string) => { $("status").textContent = t; };

const viewer = new Viewer($("viewer"));
let seg: SegmentInfo | null = null;
let vol: VolumeInfo | null = null;
let base = "";
let lastProbe: ProbeResult | null = null;
let probeGeom: Geometry | null = null;
let probeSeq = 0;   // only the newest probe request may draw
let viewTimer = 0;

const brush = new Brush($("viewer"), $("brushCanvas") as HTMLCanvasElement, viewer, async (cls, radius, pts) => {
  if (!vol || !pts.length) return;
  try {
    await api.stroke(base, cls, radius, pts, strokeLayer(panel.state.view, vol.depth));
    await viewer.refreshLabels();
  } catch (e) { status("Stroke failed: " + (e as Error).message); }
}, () => paintBlockReason(panel.state.view.deep), (why) => status(why));

const store = new AidStore(api);

function showAids(doc: Annotations): void {
  aids.setDoc(doc, aids.voxelUm);
  panel.setPins(aids.doc.pins);
  panel.setAutoNotink(!!aids.doc.auto_notink);
}

const aids = new Aids($("viewer"), $("aidsCanvas") as HTMLCanvasElement, viewer, async (doc) => {
  if (!vol) return;
  panel.setPins(doc.pins);
  const startedFor = base;
  try {
    const saved = await store.save(startedFor, doc);
    if (!resultStillCurrent(startedFor, base)) return;   // user switched segment meanwhile
    showAids(saved);                                     // with what other tabs changed
    panel.aidsMessage("");
  }
  catch (e) {
    panel.aidsMessage(e instanceof HttpError && (e.status === 404 || e.status === 405)
      ? "Not saved: the scrollkit server is out of date. Stop it (Ctrl+C) and run `scrollkit serve` again."
      : `Not saved: ${(e as Error).message}. Trying again with your next change; do not close this page.`);
  }
}, () => panel.state.view.layer, () => panel.state.view.deep);

const panel = new Panel($("panel"), {
  view: (v) => {
    clearTimeout(viewTimer);
    viewTimer = window.setTimeout(() => { if (vol) viewer.setView(v); writeHash(); }, 120);
    redrawProbe();
  },
  pred: (p, opacityOnly) => {
    if (opacityOnly) return viewer.setPredictionOpacity(p.opacity);
    // "Lines: strongest hits" needs the line model; tiles never wait for it, so build it first
    if (p.name === "@lines" && p.visible && !aids.bands) return detectLines(false).then(() => viewer.setPrediction(panel.state.pred));
    return viewer.setPrediction(p);
  },
  labelsVisible: (on) => viewer.setLabelsVisible(on),
  tool: (t) => { brush.tool = t; brush.clear(); aids.tool = t; aids.draw(); },
  brush: (px) => { brush.sizePx = px; },
  undo: () => undo(),
  aids: (p) => { aids.params = p; aids.draw(); },
  repeatLine: () => { if (!aids.repeatLastLine()) panel.aidsMessage("Draw a line first (L, then drag along a row of text)."); },
  clearAids: () => aids.clearAll(),
  detectLines: () => detectLines(),
  shadeBands: (on) => { aids.shadeBands = on; aids.draw(); },
  autoNotink: (on) => aids.setAutoNotink(on),
  probePick: (chartX) => {
    if (!probeGeom || !lastProbe) return;
    const l = layerAtX(chartX, probeGeom);
    const depth = lastProbe.layers.length;
    if (l >= 0 && l < depth) { panel.setDeepOffset(null); panel.setLayer(l); }
    else if (lastProbe.deep) panel.setDeepOffset(Math.max(-60, Math.min(60, l - Math.floor(depth / 2))));
  },
  selectRun: (id) => {
    selectedRun = id;
    const r = runs.find((q) => q.id === id);
    panel.setRuns(runs, selectedRun);
    panel.setUncertain(r?.uncertain ?? []);
    if (r && !(r.has_prediction && panel.selectPrediction(`mine-${id}`)))
      status(r.has_prediction ? "Reload the page to list this run's map." : "This run has no ink map for this scan.");
  },
  goToPlace: (p) => {
    panel.setDeepOffset(null);
    panel.setLayer(p.layer);
    viewer.centerOn(p.x, p.y);
  },
  goToPin: (id) => {
    const p = aids.doc.pins.find((q) => q.id === id);
    if (!p) return;
    panel.setLayer(p.layer);
    panel.setDeepOffset(p.offset ?? null);
    viewer.centerOn(p.x, p.y);
  },
  exportLabels: async (format) => {
    if (!vol) return;
    panel.exportMessage("exporting…");
    try {
      const r = await api.exportLabels(base, format);
      panel.exportMessage("Saved: " + r.path + (r.note ? ` (${r.note})` : ""));
    }
    catch (e) { panel.exportMessage("Export failed: " + (e as Error).message); }
  },
  export3d: async (below, above) => {
    if (!vol) return;
    panel.exportMessage("projecting labels into the 3D volume…");
    panel.export3dRunning(true);
    try {
      const r = await api.export3d(base, below, above);
      panel.exportMessage(`Saved: ${r.path} (${r.voxels.ink.toLocaleString()} ink, ${r.voxels.notink.toLocaleString()} not-ink voxels)`);
    }
    catch (e) { panel.exportMessage("3D export failed: " + (e as Error).message); }
    finally { panel.export3dRunning(false); }
  },
});


async function undo(): Promise<void> {
  if (!vol) return;
  const r = await api.undo(base);
  if (r.bbox) await viewer.refreshLabels();
  else status("Nothing to undo");
}

// ---------- URL hash state ----------
function readHash(): Record<string, string> {
  return Object.fromEntries(new URLSearchParams(location.hash.slice(1)));
}
function writeHash(): void {
  if (!seg || !vol) return;
  const v = viewer.getViewState();
  const h = new URLSearchParams({ s: seg.scroll, g: seg.segment, v: vol.name, l: String(panel.state.view.layer), x: String(v.x), y: String(v.y), z: String(v.z) });
  history.replaceState(null, "", "#" + h.toString());
}
let hashTimer = 0;
viewer.osd.addHandler("viewport-change", () => { clearTimeout(hashTimer); hashTimer = window.setTimeout(writeHash, 400); });

// ---------- selection ----------
async function chooseScroll(scroll: string, segment?: string): Promise<void> {
  ($("scroll") as HTMLSelectElement).value = scroll;
  status("loading segments…");
  const list = await api.segments(scroll);
  $("segments").innerHTML = list.map((s) => `<option value="${s}">`).join("");
  const input = $("segment") as HTMLInputElement;
  input.value = segment && list.includes(segment) ? segment : list[0] ?? "";
  status("");
  if (input.value) await chooseSegment(scroll, input.value);
}

async function chooseSegment(scroll: string, segment: string, volume?: string, layer?: number, at?: { x: number; y: number; z: number }): Promise<void> {
  status("loading segment…");
  try { seg = await api.segment(scroll, segment); }
  catch (e) { status((e as Error).message); return; }
  const sel = $("volume") as HTMLSelectElement;
  sel.innerHTML = seg.volumes.map((v) => `<option>${v.name}</option>`).join("");
  sel.value = volume && seg.volumes.some((v) => v.name === volume) ? volume : seg.volumes[0].name;
  await chooseVolume(sel.value, layer, at);
}

async function chooseVolume(name: string, layer?: number, at?: { x: number; y: number; z: number }): Promise<void> {
  if (!seg) return;
  vol = seg.volumes.find((v) => v.name === name)!;
  base = segBase(seg.scroll, seg.segment, vol.name);
  lastProbe = null; probeGeom = null; probeSeq++; panel.clearProbe();   // never show another segment's profile
  panel.setDepth(vol.depth, layer);
  // a run's own map exists once per scan: list only the one for this scan
  const preds = seg.predictions.filter((p) => !p.name.startsWith("mine-") || p.volume_hint === (vol!.source ?? vol!.name));
  const preferred = preds.find((p) => p.volume_hint === (vol!.source ?? vol!.name))?.name ?? null;
  const virtual = seg.virtual_predictions ?? [];
  panel.setPredictions(preds, virtual.includes("@agree") ? "@agree" : preferred, virtual);
  status("");
  aids.setDoc(store.known(base), null);   // never an empty document: saving it would read as "delete all"
  panel.setPins(aids.doc.pins);
  const other = vol.comparable?.[0] ?? null;
  panel.setComparable(other);
  panel.setDeep(!!vol.deep, vol.deep_reason);
  await viewer.open(base, vol, panel.state.view, panel.state.pred);
  await viewer.setOther(other ? { base: segBase(seg.scroll, seg.segment, other), name: other } : null);
  const voxelUm = vol.voxel_um ?? voxelFromName(vol.name);
  aids.setDoc(aids.doc, voxelUm);
  aids.bands = null;
  panel.linesMessage("");
  panel.setLinesAvailable(preds.length > 0);
  selectedRun = null;
  refreshModel();
  try {
    const startedFor = base;
    const doc = await store.load(startedFor);
    if (!resultStillCurrent(startedFor, base)) return;
    showAids(doc);
    panel.aidsMessage("");
    await aids.save();   // whatever could not be saved on an earlier visit; usually nothing
  }
  catch (e) {
    const msg = (e as Error).message;
    panel.aidsMessage(e instanceof HttpError && e.status === 404
      ? "The scrollkit server is out of date: stop it (Ctrl+C) and run `scrollkit serve` again to save aids and pins."
      : "Could not load aids: " + msg);
  }
  if (!voxelUm) panel.aidsMessage("Unknown voxel size: letter templates and scale bar are off.");
  if (at) viewer.setViewState(at);
  writeHash();
}

$("scroll").addEventListener("change", (e) => chooseScroll((e.target as HTMLSelectElement).value));
$("segment").addEventListener("change", (e) => {
  const v = (e.target as HTMLInputElement).value;
  if (v) chooseSegment(($("scroll") as HTMLSelectElement).value, v);
});
$("volume").addEventListener("change", (e) => chooseVolume((e.target as HTMLSelectElement).value));

// ---------- keyboard ----------
const typing = (e: KeyboardEvent) => e.target instanceof HTMLInputElement && e.target.type !== "range" || e.target instanceof HTMLSelectElement;
window.addEventListener("keydown", (e) => {
  if (typing(e)) return;
  if (e.code === "Space") { brush.spaceHeld = aids.spaceHeld = true; brush.clear(); aids.draw(); e.preventDefault(); return; }
  if ((e.ctrlKey || e.metaKey) && e.key.toLowerCase() === "z") { e.preventDefault(); undo(); return; }
  const k = e.key.toLowerCase();
  if (k === "[") panel.stepLayer(-1);
  else if (k === "]") panel.stepLayer(1);
  else if (k === "1") panel.setTool("ink");
  else if (k === "2") panel.setTool("notink");
  else if (k === "e") panel.setTool("erase");
  else if (k === "v") panel.setTool("pan");
  else if (k === "p") panel.togglePrediction();
  else if (k === "g") panel.setTool("letter");
  else if (k === "l") panel.setTool("line");
  else if (k === "k") panel.setTool("pin");
  else if (k === "d") panel.setTool("probe");
  else if (k === "f") panel.toggleFiber();
  else if (k === "m") { status(viewer.toggleMirror() ? "Mirrored view (M to undo)" : ""); aids.draw(); }
  else if (k === "b") {
    const other = vol?.comparable?.[0];
    if (!other) status("This segment has no other scan to blink to.");
    else status(viewer.toggleBlink() ? `Showing the other scan (${other.replace(/^.*volume-/, "")}) — B to go back` : "");
  }
});
window.addEventListener("keyup", (e) => { if (e.code === "Space") brush.spaceHeld = aids.spaceHeld = false; });

// ---------- model runs (Colab, via the Drive folder) ----------
let runs: RunSummary[] = [];
let selectedRun: string | null = null;
let modelSeq = 0;
async function refreshModel(): Promise<void> {
  const seq = ++modelSeq;
  try {
    const st = await api.driveStatus();
    if (seq !== modelSeq) return;
    panel.setDrive(syncText(st, Date.now() / 1000), st.enabled);
    if (!st.enabled || !vol) return;
    const r = await api.runs(base);
    if (seq !== modelSeq) return;
    runs = r.runs;
    if (selectedRun && !runs.some((q) => q.id === selectedRun)) selectedRun = null;
    panel.setRuns(runs, selectedRun);
    panel.setUncertain(runs.find((q) => q.id === selectedRun)?.uncertain ?? []);
  } catch { /* server restarting or out of date */ }
}
setInterval(refreshModel, 60_000);

// ---------- cache meter ----------
async function cacheMeter(): Promise<void> {
  try {
    const c = await api.cache();
    $("cache").textContent = `Cache: ${(c.used_bytes / 1024 ** 3).toFixed(2)} / ${(c.limit_bytes / 1024 ** 3).toFixed(0)} GB`;
  } catch { /* server restarting */ }
}
setInterval(cacheMeter, 10_000);

// ---------- start ----------
(async () => {
  cacheMeter();
  const scrolls = await api.scrolls();
  $("scroll").innerHTML = scrolls.map((s) => `<option>${s}</option>`).join("");
  const h = readHash();
  const at = h.x ? { x: +h.x, y: +h.y, z: +h.z } : undefined;
  const scroll = h.s && scrolls.includes(h.s) ? h.s : DEFAULT.s;
  if (h.g) {
    ($("scroll") as HTMLSelectElement).value = scroll;
    api.segments(scroll).then((list) => { $("segments").innerHTML = list.map((s) => `<option value="${s}">`).join(""); });
    ($("segment") as HTMLInputElement).value = h.g;
    await chooseSegment(scroll, h.g, h.v, h.l ? +h.l : undefined, at);
  } else {
    await chooseScroll(scroll, DEFAULT.g);
  }
})().catch((e) => status(String(e)));

/** addGuides=false (automatic use by the overlay) only loads the bands, so guide lines are not duplicated. */
async function detectLines(addGuides = true): Promise<void> {
  if (!vol) return;
  panel.linesMessage("Detecting text lines… (the first time downloads every prediction of the segment)");
  const startedFor = base;
  try {
    const m = await api.textlines(startedFor);
    if (!resultStillCurrent(startedFor, base)) return;   // user switched segment meanwhile
    aids.bands = m;
    aids.shadeBands = panel.shadeBandsOn();
    if (addGuides) aids.addGuides(m.lines); else aids.draw();
    const um = vol.voxel_um ?? voxelFromName(vol.name);
    const mm = um ? ` · spacing ${(m.period * um / 1000).toFixed(2)} mm` : "";
    panel.linesMessage(`${m.lines.length} line pieces${mm}. Delete wrong ones with Shift+click; pick "Lines: strongest hits" above.`);
  } catch (e) {
    if (!resultStillCurrent(startedFor, base)) return;
    panel.linesMessage("Could not detect lines: " + (e as Error).message);
  }
}

// ---- depth probe (D) -------------------------------------------------------------------------------

function probeCurrent(): number {
  const v = panel.state.view;
  return v.deep === null ? v.layer : Math.floor((vol?.depth ?? 33) / 2) + v.deep;
}

function redrawProbe(): void {
  if (lastProbe) probeGeom = drawProbe(panel.probeCanvas(), lastProbe, probeCurrent());
}

$("viewer").addEventListener("pointerdown", async (e) => {
  if (panel.state.tool !== "probe" || e.button !== 0 || !vol || !viewer.ready()) return;
  e.stopPropagation();
  e.preventDefault();
  const r = $("viewer").getBoundingClientRect();
  const [x, y] = viewer.toImage(e.clientX - r.left, e.clientY - r.top);
  const startedFor = base;
  const seq = ++probeSeq;
  panel.probeMessage(`Probing x ${Math.round(x)}, y ${Math.round(y)}…`);
  try {
    const p = await api.probe(startedFor, x, y);
    if (!resultStillCurrent(startedFor, base) || seq !== probeSeq) return;
    lastProbe = p;
    redrawProbe();
    const known = p.layers.map((v, i) => [v, i] as const).filter(([v]) => v !== null) as [number, number][];
    const best = known.length ? known.reduce((a, b) => (b[0] > a[0] ? b : a))[1] : null;
    panel.probeMessage(`x ${Math.round(x)}, y ${Math.round(y)} · brightest layer ${best ?? "–"}`
      + (p.deep ? " · blue: 3D scan ±60" : ` · 3D: ${p.deep_reason ?? "unavailable"}`) + " · click the chart to go to a depth");
  } catch (err) {
    panel.probeMessage("Probe failed: " + (err as Error).message);
  }
}, true);
