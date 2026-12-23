import type { Pin, PredictionInfo } from "./api";
import { formatScore, labelsUsedText, type RunSummary, type UncertainPlace } from "./model";
import { predOptions } from "./predlist";
import type { Tool } from "./brush";
import type { AidParams } from "./aids";
import type { Mode, PredParams, ViewParams } from "./viewer";

export interface PanelState { view: ViewParams; pred: PredParams; labelsVisible: boolean; tool: Tool; brushPx: number; aids: AidParams; }
export interface PanelEvents {
  view(v: ViewParams): void;
  pred(p: PredParams, opacityOnly: boolean): void;
  labelsVisible(on: boolean): void;
  tool(t: Tool): void;
  brush(px: number): void;
  undo(): void;
  exportLabels(format: "official" | "png"): void;
  export3d(below: number, above: number): void;
  aids(p: AidParams): void;
  repeatLine(): void;
  clearAids(): void;
  goToPin(id: string): void;
  detectLines(): void;
  shadeBands(on: boolean): void;
  autoNotink(on: boolean): void;
  probePick(chartX: number): void;
  selectRun(id: string): void;
  goToPlace(p: UncertainPlace): void;
}

export const PANEL_HTML = `
<h3>Depth</h3>
<label>Layer <span id="layerVal"></span><input id="layer" type="range" min="0" max="0" value="0"></label>
<label>Projection <select id="mode"><option value="single">single layer</option><option value="max">max of ±r</option><option value="mean">mean of ±r</option><option value="diff" disabled>difference vs other scan</option></select></label>
<p id="compareMsg" class="msg"></p>
<label title="Read the scroll's 3D scan along this surface, beyond the 33 layers (to the neighbouring wrap)"><input id="deepOn" type="checkbox"> read from 3D scan</label>
<label>Offset <span id="deepVal"></span> voxels<input id="deep" type="range" min="-60" max="60" value="0"></label>
<p id="deepMsg" class="msg"></p>
<label>r = <span id="radiusVal"></span><input id="radius" type="range" min="1" max="8" value="2"></label>
<h3>Depth probe</h3>
<div class="row"><button data-tool="probe" title="D">Probe a point</button></div>
<canvas id="probeChart" width="220" height="110" title="Yellow: the 33 segment layers · blue: along the normal in the 3D scan · red: current layer. Click to go there." style="width:100%;background:#111;cursor:pointer"></canvas>
<p id="probeMsg" class="msg">D, then click the image: brightness at that point through every layer.</p>
<h3>Contrast</h3>
<label>Low <span id="loVal"></span><input id="lo" type="range" min="0" max="254" value="0"></label>
<label>High <span id="hiVal"></span><input id="hi" type="range" min="1" max="255" value="255"></label>
<label title="Removes the horizontal/vertical papyrus fibre stripes; diagonal strokes and curves stay"><input id="fiberOn" type="checkbox"> fibre filter (F)</label>
<label>Strength <span id="fiberVal"></span><input id="fiber" type="range" min="10" max="100" value="70"></label>
<label>Filter <select id="fiberMode"><option value="axes">horizontal + vertical</option><option value="learned">learned from space between lines</option></select></label>
<h3>Ink prediction</h3>
<label><input id="predOn" type="checkbox" checked> show (P)</label>
<label><select id="pred" style="width:100%"></select></label>
<label>Opacity <input id="predOpacity" type="range" min="0" max="100" value="60"></label>
<label>Threshold <span id="thrVal"></span><input id="thr" type="range" min="0" max="255" value="128"></label>
<h3>Model</h3>
<p id="syncMsg" class="msg"></p>
<ol id="runList" class="pins"></ol>
<p class="msg" id="whereHead">Where to label</p>
<ol id="uncList" class="pins"></ol>
<h3>Text lines</h3>
<div class="row"><button id="detectLines" title="Find text lines from where the models see ink">Detect text lines</button></div>
<label><input id="shadeBands" type="checkbox" checked> shade text bands</label>
<label title="For 'Lines: strongest hits': keep pixels stronger than this share of the background between lines">Strongest hits: top <span id="qVal"></span> %<input id="q" type="range" min="0.1" max="10" step="0.1" value="2"></label>
<label><input id="autoNotink" type="checkbox"> use space between lines as not-ink in export</label>
<p id="linesMsg" class="msg"></p>
<h3>Labels</h3>
<label><input id="labelsOn" type="checkbox" checked> show labels</label>
<div class="row">
  <button data-tool="pan" title="V">Pan</button>
  <button data-tool="ink" title="1">Ink</button>
  <button data-tool="notink" title="2">Not ink</button>
  <button data-tool="erase" title="E">Erase</button>
</div>
<label>Brush <span id="brushVal"></span> px<input id="brush" type="range" min="2" max="80" value="12"></label>
<div class="row"><button id="undo" title="Ctrl+Z">Undo</button></div>
<h3>Reading aids</h3>
<label><input id="aidsOn" type="checkbox" checked> show aids</label>
<div class="row">
  <button data-tool="letter" title="G">Letter</button>
  <button data-tool="line" title="L">Line</button>
  <button data-tool="pin" title="K">Place pin</button>
</div>
<label>Letter <select id="aidLetter"></select></label>
<label>Letter height <span id="aidHVal"></span> mm<input id="aidH" type="range" min="0.5" max="5" step="0.1" value="2.5"></label>
<label>Line spacing <input id="aidSpacing" type="number" min="0.5" max="20" step="0.1" value="4.6" style="width:60px"> mm</label>
<label>Lines each side <input id="aidCount" type="number" min="1" max="50" value="8" style="width:60px"></label>
<div class="row"><button id="repeatLine">Repeat last line</button><button id="clearAids">Clear aids</button></div>
<p id="aidsMsg" class="msg"></p>
<h3>Places</h3>
<ol id="pinList" class="pins"></ol>
<h3>Export</h3>
<div class="row"><button id="expOfficial">Official (zarr)</button><button id="expPng">PNG</button></div>
<div class="row" title="Each labelled surface pixel becomes a run of voxels along the surface normal, in the scroll's 3D volume (0 none, 1 not ink, 2 ink)"><button id="exp3d">3D labels (scroll volume)</button>
<label>± <input id="exp3dThick" type="number" min="0" max="60" value="2" style="width:3.5em"> vox</label></div>
<p id="exportMsg" class="msg"></p>
<h3>Keys</h3>
<p class="keys">[ ] layer · F fibre filter · B blink scans · M mirror · 1 ink · 2 not ink · E erase · V pan · D depth probe · G letter · L line · K place pin · Shift+click delete aid · Space+drag pan · Ctrl+Z undo · P prediction</p>`;

export class Panel {
  state: PanelState = {
    view: { layer: 0, mode: "single", radius: 2, lo: 0, hi: 255, fiber: 0, fibermode: "axes", deep: null },
    pred: { name: null, visible: true, opacity: 0.6, threshold: 128, q: 0.98 },
    labelsVisible: true,
    tool: "pan",
    brushPx: 12,
    aids: { letter: "Τ", heightMm: 2.5, spacingMm: 4.6, count: 8, visible: true },
  };
  private $ = <T extends HTMLElement>(id: string) => this.root.querySelector<T>(`#${id}`)!;

  constructor(private root: HTMLElement, private ev: PanelEvents) {
    root.innerHTML = PANEL_HTML;
    const viewInputs = ["layer", "mode", "radius", "lo", "hi", "fiberOn", "fiber", "fiberMode", "deepOn", "deep"];
    viewInputs.forEach((id) => this.$(id).addEventListener("input", () => this.readView(true)));
    ["predOn", "pred", "thr", "q"].forEach((id) => this.$(id).addEventListener("input", () => this.readPred(false)));
    this.$("predOpacity").addEventListener("input", () => this.readPred(true));
    this.$<HTMLInputElement>("labelsOn").addEventListener("input", (e) => {
      this.state.labelsVisible = (e.target as HTMLInputElement).checked;
      ev.labelsVisible(this.state.labelsVisible);
    });
    this.$("probeChart").addEventListener("click", (e) => {
      const c = this.$<HTMLCanvasElement>("probeChart");
      const r = c.getBoundingClientRect();
      ev.probePick(((e.clientX - r.left) / r.width) * c.width);
    });
    root.querySelectorAll<HTMLButtonElement>("[data-tool]").forEach((b) =>
      b.addEventListener("click", () => this.setTool(b.dataset.tool as Tool)),
    );
    this.$("brush").addEventListener("input", (e) => {
      this.state.brushPx = +(e.target as HTMLInputElement).value;
      this.$("brushVal").textContent = String(this.state.brushPx);
      ev.brush(this.state.brushPx);
    });
    this.$("undo").addEventListener("click", () => ev.undo());
    this.$("expOfficial").addEventListener("click", () => ev.exportLabels("official"));
    this.$("expPng").addEventListener("click", () => ev.exportLabels("png"));
    const b3 = this.$<HTMLButtonElement>("exp3d");
    b3.addEventListener("click", () => {
      const t = Math.max(0, Math.min(60, Math.round(Number(this.$<HTMLInputElement>("exp3dThick").value) || 0)));
      if (b3.disabled) return;
      ev.export3d(t, t);
    });
    this.$("aidLetter").innerHTML = [..."ΑΒΓΔΕΖΗΘΙΚΛΜΝΞΟΠΡΣΤΥΦΧΨΩ"].map((l) => `<option>${l}</option>`).join("");
    this.$<HTMLSelectElement>("aidLetter").value = "Τ";
    ["aidsOn", "aidLetter", "aidH", "aidSpacing", "aidCount"].forEach((id) => this.$(id).addEventListener("input", () => this.readAids()));
    this.$("repeatLine").addEventListener("click", () => ev.repeatLine());
    this.$("clearAids").addEventListener("click", () => { if (confirm("Delete all letter templates and guide lines of this segment?")) ev.clearAids(); });
    this.$("detectLines").addEventListener("click", () => ev.detectLines());
    this.$<HTMLInputElement>("shadeBands").addEventListener("input", (e) => ev.shadeBands((e.target as HTMLInputElement).checked));
    this.$<HTMLInputElement>("autoNotink").addEventListener("input", (e) => ev.autoNotink((e.target as HTMLInputElement).checked));
    this.$("brushVal").textContent = "12";
    this.setTool("pan");
    this.labels();
  }

  private labels(): void {
    const v = this.state.view;
    this.$("layerVal").textContent = String(v.layer);
    this.$("radiusVal").textContent = String(v.radius);
    this.$("loVal").textContent = String(v.lo);
    this.$("hiVal").textContent = String(v.hi);
    this.$("thrVal").textContent = String(this.state.pred.threshold);
    this.$("qVal").textContent = (100 - this.state.pred.q * 100).toFixed(1);
    this.$<HTMLInputElement>("radius").disabled = v.mode === "single";
    this.$("fiberVal").textContent = this.$<HTMLInputElement>("fiber").value;
    const d = +this.$<HTMLInputElement>("deep").value;
    const mid = Math.floor((+this.$<HTMLInputElement>("layer").max + 1) / 2);
    this.$("deepVal").textContent = `${d > 0 ? "+" : ""}${d} (≈ layer ${mid + d})`;
    this.$("aidHVal").textContent = this.state.aids.heightMm.toFixed(1);
  }

  private readView(emit: boolean): void {
    const n = (id: string) => +this.$<HTMLInputElement>(id).value;
    let lo = n("lo"), hi = n("hi");
    if (lo >= hi) { hi = Math.min(lo + 1, 255); lo = hi - 1; this.$<HTMLInputElement>("lo").value = String(lo); this.$<HTMLInputElement>("hi").value = String(hi); }
    const fiberOn = this.$<HTMLInputElement>("fiberOn").checked;
    this.state.view = {
      layer: n("layer"), mode: this.$<HTMLSelectElement>("mode").value as Mode, radius: n("radius"), lo, hi,
      fiber: fiberOn ? n("fiber") : 0, fibermode: this.$<HTMLSelectElement>("fiberMode").value as "axes" | "learned",
      deep: this.$<HTMLInputElement>("deepOn").checked ? n("deep") : null,
    };
    this.labels();
    if (emit) this.ev.view(this.state.view);
  }

  private readPred(opacityOnly: boolean, emit = true): void {
    this.state.pred = {
      name: this.$<HTMLSelectElement>("pred").value || null,
      visible: this.$<HTMLInputElement>("predOn").checked,
      opacity: +this.$<HTMLInputElement>("predOpacity").value / 100,
      threshold: +this.$<HTMLInputElement>("thr").value,
      q: 1 - +this.$<HTMLInputElement>("q").value / 100,
    };
    this.labels();
    if (emit) this.ev.pred(this.state.pred, opacityOnly);
  }

  setDepth(depth: number, layer?: number): void {
    const el = this.$<HTMLInputElement>("layer");
    el.max = String(depth - 1);
    el.value = String(layer ?? Math.floor(depth / 2));
    this.readView(false);
  }

  stepLayer(d: number): void {
    const el = this.$<HTMLInputElement>("layer");
    el.value = String(Math.min(Math.max(+el.value + d, 0), +el.max));
    this.readView(true);
  }

  /** Lists the maps of a segment that is about to open; the viewer takes the chosen one from `state` then. */
  setPredictions(list: PredictionInfo[], preferred: string | null, virtual: string[] = []): void {
    const sel = this.$<HTMLSelectElement>("pred");
    sel.replaceChildren(new Option("(none)", ""));
    for (const o of predOptions(list, virtual)) {
      const opt = new Option(o.label, o.value);
      opt.title = o.title;
      sel.add(opt);
    }
    sel.value = preferred ?? "";
    this.readPred(false, false);
  }

  /** Enables "difference vs other scan" (and tells about B) when the segment has another scan on the same grid. */
  setComparable(other: string | null): void {
    const opt = this.$<HTMLSelectElement>("mode").querySelector<HTMLOptionElement>('option[value="diff"]')!;
    opt.disabled = !other;
    if (!other && this.state.view.mode === "diff") { this.$<HTMLSelectElement>("mode").value = "single"; this.readView(false); }
    this.$("compareMsg").textContent = other ? `Other scan: ${other.replace(/^.*volume-/, "")} · B blinks between scans` : "";
  }

  setDeep(available: boolean, reason: string | null | undefined): void {
    const el = this.$<HTMLInputElement>("deepOn");
    el.disabled = !available;
    if (!available && el.checked) { el.checked = false; this.readView(false); }
    this.$("deepMsg").textContent = available ? "" : `3D scan view unavailable: ${reason ?? "unknown"}`;
    const b = this.$<HTMLButtonElement>("exp3d");
    b.disabled = !available;
    b.title = available ? "Project the hand labels into the scroll's 3D volume" : `Unavailable: ${reason ?? "unknown"}`;
  }

  toggleFiber(): void {
    const el = this.$<HTMLInputElement>("fiberOn");
    el.checked = !el.checked;
    this.readView(true);
  }

  togglePrediction(): void {
    const el = this.$<HTMLInputElement>("predOn");
    el.checked = !el.checked;
    this.readPred(false);
  }

  setTool(t: Tool): void {
    this.state.tool = t;
    this.root.querySelectorAll<HTMLButtonElement>("[data-tool]").forEach((b) => b.classList.toggle("active", b.dataset.tool === t));
    this.ev.tool(t);
  }

  private readAids(): void {
    const num = (id: string, lo: number, hi: number, d: number) => {
      const v = +this.$<HTMLInputElement>(id).value;
      return Number.isFinite(v) && v >= lo && v <= hi ? v : d;
    };
    this.state.aids = {
      letter: this.$<HTMLSelectElement>("aidLetter").value,
      heightMm: num("aidH", 0.5, 5, 2.5),
      spacingMm: num("aidSpacing", 0.5, 20, 4.6),
      count: Math.round(num("aidCount", 1, 50, 8)),
      visible: this.$<HTMLInputElement>("aidsOn").checked,
    };
    this.labels();
    this.ev.aids(this.state.aids);
  }

  /** Turns the 3D-scan view on at `offset`, or off for null (when it is available at all). */
  probeCanvas(): HTMLCanvasElement { return this.$<HTMLCanvasElement>("probeChart"); }

  probeMessage(t: string): void { this.$("probeMsg").textContent = t; }

  /** While a 3D export runs the button stays disabled (a double click would start a second one). */
  export3dRunning(on: boolean): void {
    const b = this.$<HTMLButtonElement>("exp3d");
    if (on) { b.dataset.wasDisabled = String(b.disabled); b.disabled = true; }
    else { b.disabled = b.dataset.wasDisabled === "true"; }
  }

  clearProbe(): void {
    const c = this.probeCanvas();
    c.getContext("2d")?.clearRect(0, 0, c.width, c.height);
    this.probeMessage("D, then click the image: brightness at that point through every layer.");
  }

  setDeepOffset(offset: number | null): void {
    const on = this.$<HTMLInputElement>("deepOn");
    if (offset !== null && on.disabled) return;
    on.checked = offset !== null;
    if (offset !== null) this.$<HTMLInputElement>("deep").value = String(offset);
    this.readView(true);
  }

  setLayer(layer: number): void {
    const el = this.$<HTMLInputElement>("layer");
    el.value = String(Math.min(Math.max(layer, 0), +el.max));
    this.readView(true);
  }

  setPins(pins: Pin[]): void {
    const list = this.$("pinList");
    list.innerHTML = "";
    if (!pins.length) { list.innerHTML = `<li class="empty">No places yet: K, then click.</li>`; return; }
    pins.forEach((p, i) => {
      const li = document.createElement("li");
      li.textContent = `#${i + 1} · layer ${p.layer} · x ${Math.round(p.x)} y ${Math.round(p.y)}${p.note ? " · " + p.note : ""}`;
      li.title = "Go to this place";
      li.addEventListener("click", () => this.ev.goToPin(p.id));
      list.appendChild(li);
    });
  }

  /** Drive mirror line; the runs lists only make sense with a Drive folder. */
  setDrive(text: string, enabled: boolean): void {
    this.$("syncMsg").textContent = text;
    for (const id of ["runList", "whereHead", "uncList"]) this.$(id).hidden = !enabled;
  }

  setRuns(runs: RunSummary[], selected: string | null): void {
    const list = this.$("runList");
    list.innerHTML = "";
    if (!runs.length) {
      list.innerHTML = `<li class="empty">No training runs yet: run "Ucz" in the Colab notebook.</li>`;
      return;
    }
    for (const r of runs) {
      const li = document.createElement("li");
      const val = r.val?.f1 != null ? ` · own check F1 ${r.val.f1.toFixed(2)}` : "";
      const used = labelsUsedText(r);
      li.textContent = `${r.id.slice(0, 4)} · ${r.created.slice(0, 16).replace("T", " ")} · held-out ${formatScore(r.base_heldout, r.heldout)}${val}${used ? " · " + used : ""}`;
      li.title = (r.has_prediction ? "Show this run's ink map" : "This run has no map for this scan")
        + (r.heldout_segment ? ` · held-out segment ${r.heldout_segment}` : "");
      if (r.id === selected) li.style.fontWeight = "bold";
      li.addEventListener("click", () => this.ev.selectRun(r.id));
      list.appendChild(li);
    }
  }

  setUncertain(places: UncertainPlace[]): void {
    const list = this.$("uncList");
    list.innerHTML = "";
    if (!places.length) { list.innerHTML = `<li class="empty">Pick a run to see where the model is unsure.</li>`; return; }
    places.forEach((p, i) => {
      const li = document.createElement("li");
      li.textContent = `#${i + 1} · x ${Math.round(p.x)} y ${Math.round(p.y)} · p ${p.p.toFixed(2)}${p.why ? " · " + p.why : ""}`;
      li.title = "Go there and label it";
      li.addEventListener("click", () => this.ev.goToPlace(p));
      list.appendChild(li);
    });
  }

  /** Shows a named prediction (e.g. a run's mine-<id> map) if it is in the list. */
  selectPrediction(name: string): boolean {
    const sel = this.$<HTMLSelectElement>("pred");
    if (![...sel.options].some((o) => o.value === name)) return false;
    sel.value = name;
    this.$<HTMLInputElement>("predOn").checked = true;
    this.readPred(false);
    return true;
  }

  setAutoNotink(on: boolean): void { this.$<HTMLInputElement>("autoNotink").checked = on; }

  /** Text lines come from the predictions: without any, detection and the interline not-ink are unavailable. */
  setLinesAvailable(available: boolean): void {
    this.$<HTMLButtonElement>("detectLines").disabled = !available;
    this.$<HTMLInputElement>("autoNotink").disabled = !available;
    if (!available) this.linesMessage("Text lines need ink predictions; this segment has none.");
  }

  shadeBandsOn(): boolean { return this.$<HTMLInputElement>("shadeBands").checked; }

  linesMessage(text: string): void { this.$("linesMsg").textContent = text; }

  aidsMessage(text: string): void { this.$("aidsMsg").textContent = text; }

  exportMessage(text: string): void { this.$("exportMsg").textContent = text; }
}
