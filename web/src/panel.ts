import type { PredictionInfo } from "./api";
import type { Tool } from "./brush";
import type { Mode, PredParams, ViewParams } from "./viewer";

export interface PanelState { view: ViewParams; pred: PredParams; labelsVisible: boolean; tool: Tool; brushPx: number; }
export interface PanelEvents {
  view(v: ViewParams): void;
  pred(p: PredParams, opacityOnly: boolean): void;
  labelsVisible(on: boolean): void;
  tool(t: Tool): void;
  brush(px: number): void;
  undo(): void;
  exportLabels(format: "official" | "png"): void;
}

const html = `
<h3>Depth</h3>
<label>Layer <span id="layerVal"></span><input id="layer" type="range" min="0" max="0" value="0"></label>
<label>Projection <select id="mode"><option value="single">single layer</option><option value="max">max of ±r</option><option value="mean">mean of ±r</option></select></label>
<label>r = <span id="radiusVal"></span><input id="radius" type="range" min="1" max="8" value="2"></label>
<h3>Contrast</h3>
<label>Low <span id="loVal"></span><input id="lo" type="range" min="0" max="254" value="0"></label>
<label>High <span id="hiVal"></span><input id="hi" type="range" min="1" max="255" value="255"></label>
<h3>Ink prediction</h3>
<label><input id="predOn" type="checkbox" checked> show (P)</label>
<label><select id="pred" style="width:100%"></select></label>
<label>Opacity <input id="predOpacity" type="range" min="0" max="100" value="60"></label>
<label>Threshold <span id="thrVal"></span><input id="thr" type="range" min="0" max="255" value="128"></label>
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
<h3>Export</h3>
<div class="row"><button id="expOfficial">Official (zarr)</button><button id="expPng">PNG</button></div>
<p id="exportMsg" class="msg"></p>
<h3>Keys</h3>
<p class="keys">[ ] layer · 1 ink · 2 not ink · E erase · V pan · Space+drag pan · Ctrl+Z undo · P prediction</p>`;

export class Panel {
  state: PanelState = {
    view: { layer: 0, mode: "single", radius: 2, lo: 0, hi: 255 },
    pred: { name: null, visible: true, opacity: 0.6, threshold: 128 },
    labelsVisible: true,
    tool: "pan",
    brushPx: 12,
  };
  private $ = <T extends HTMLElement>(id: string) => this.root.querySelector<T>(`#${id}`)!;

  constructor(private root: HTMLElement, private ev: PanelEvents) {
    root.innerHTML = html;
    const viewInputs = ["layer", "mode", "radius", "lo", "hi"];
    viewInputs.forEach((id) => this.$(id).addEventListener("input", () => this.readView(true)));
    ["predOn", "pred", "thr"].forEach((id) => this.$(id).addEventListener("input", () => this.readPred(false)));
    this.$("predOpacity").addEventListener("input", () => this.readPred(true));
    this.$<HTMLInputElement>("labelsOn").addEventListener("input", (e) => {
      this.state.labelsVisible = (e.target as HTMLInputElement).checked;
      ev.labelsVisible(this.state.labelsVisible);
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
    this.$<HTMLInputElement>("radius").disabled = v.mode === "single";
  }

  private readView(emit: boolean): void {
    const n = (id: string) => +this.$<HTMLInputElement>(id).value;
    let lo = n("lo"), hi = n("hi");
    if (lo >= hi) { hi = Math.min(lo + 1, 255); lo = hi - 1; this.$<HTMLInputElement>("lo").value = String(lo); this.$<HTMLInputElement>("hi").value = String(hi); }
    this.state.view = { layer: n("layer"), mode: this.$<HTMLSelectElement>("mode").value as Mode, radius: n("radius"), lo, hi };
    this.labels();
    if (emit) this.ev.view(this.state.view);
  }

  private readPred(opacityOnly: boolean): void {
    this.state.pred = {
      name: this.$<HTMLSelectElement>("pred").value || null,
      visible: this.$<HTMLInputElement>("predOn").checked,
      opacity: +this.$<HTMLInputElement>("predOpacity").value / 100,
      threshold: +this.$<HTMLInputElement>("thr").value,
    };
    this.labels();
    this.ev.pred(this.state.pred, opacityOnly);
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

  setPredictions(list: PredictionInfo[], preferred: string | null): void {
    const sel = this.$<HTMLSelectElement>("pred");
    sel.innerHTML = `<option value="">(none)</option>` + list.map((p) => `<option>${p.name}</option>`).join("");
    sel.value = preferred ?? "";
    this.readPred(false);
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

  exportMessage(text: string): void { this.$("exportMsg").textContent = text; }
}
