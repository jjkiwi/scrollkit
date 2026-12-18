import OpenSeadragon from "openseadragon";
import type { VolumeInfo } from "./api";

export type Mode = "single" | "max" | "mean";
export interface ViewParams { layer: number; mode: Mode; radius: number; lo: number; hi: number; fiber: number; fibermode: "axes" | "learned"; }
export interface PredParams { name: string | null; visible: boolean; opacity: number; threshold: number; q: number; }

const TILE = 256;
type UrlFn = (volLevel: number, ty: number, tx: number) => string;

/** Three stacked tiled images: volume, prediction overlay, labels. Level 0 of the volume = full resolution. */
export class Viewer {
  readonly osd: OpenSeadragon.Viewer;
  private vol: VolumeInfo | null = null;
  private base = "";
  private items: { volume?: OpenSeadragon.TiledImage; pred?: OpenSeadragon.TiledImage; labels?: OpenSeadragon.TiledImage } = {};
  private labelsVersion = 0;

  constructor(el: HTMLElement) {
    this.osd = OpenSeadragon({
      element: el,
      showNavigationControl: false,
      showNavigator: true,
      navigatorPosition: "BOTTOM_RIGHT",
      maxZoomPixelRatio: 8,
      imageSmoothingEnabled: false,
      gestureSettingsMouse: { clickToZoom: false, dblClickToZoom: true },
      animationTime: 0.4,
      immediateRender: false,
    });
  }

  private source(fn: UrlFn): object {
    const v = this.vol!;
    const [, h, w] = v.levels[0];
    const maxLevel = Math.ceil(Math.log2(Math.max(w, h)));
    const minLevel = Math.max(maxLevel - (v.levels.length - 1), 0);
    return {
      width: w, height: h, tileSize: TILE, tileOverlap: 0, minLevel, maxLevel,
      getTileUrl: (level: number, x: number, y: number) => fn(maxLevel - level, y, x),
    };
  }

  private add(key: keyof Viewer["items"], fn: UrlFn, index: number, opacity = 1): Promise<void> {
    const old = this.items[key];
    return new Promise((resolve) => {
      this.osd.addTiledImage({
        tileSource: this.source(fn) as OpenSeadragon.TileSourceOptions,
        index: old ? this.osd.world.getIndexOfItem(old) : Math.min(index, this.osd.world.getItemCount()),
        replace: !!old,
        opacity,
        success: (e: { item: OpenSeadragon.TiledImage }) => { this.items[key] = e.item; resolve(); },
        error: () => resolve(),
      } as unknown as OpenSeadragon.TiledImageOptions);
    });
  }

  async open(base: string, vol: VolumeInfo, view: ViewParams, pred: PredParams): Promise<void> {
    this.osd.world.removeAll();
    this.items = {};
    this.base = base;
    this.vol = vol;
    await this.setView(view);
    await this.setPrediction(pred);
    await this.refreshLabels();
  }

  setView(p: ViewParams): Promise<void> {
    const q = `layer=${p.layer}&mode=${p.mode}&radius=${p.radius}&lo=${p.lo}&hi=${p.hi}` + (p.fiber ? `&fiber=${p.fiber}&fibermode=${p.fibermode}` : "");
    return this.add("volume", (l, y, x) => `api/tiles/volume/${this.base}/${l}/${y}/${x}.webp?${q}`, 0);
  }

  async setPrediction(p: PredParams): Promise<void> {
    if (!p.name || !p.visible) {
      if (this.items.pred) { this.osd.world.removeItem(this.items.pred); delete this.items.pred; }
      return;
    }
    const name = encodeURIComponent(p.name);
    await this.add("pred", (l, y, x) => `api/tiles/pred/${this.base}/${name}/${l}/${y}/${x}.png?threshold=${p.threshold}&q=${p.q}`, 1, p.opacity);
  }

  setPredictionOpacity(o: number): void { this.items.pred?.setOpacity(o); }

  refreshLabels(): Promise<void> {
    const v = ++this.labelsVersion;
    return this.add("labels", (l, y, x) => `api/tiles/labels/${this.base}/${l}/${y}/${x}.png?v=${v}`, 2);
  }

  setLabelsVisible(on: boolean): void { this.items.labels?.setOpacity(on ? 1 : 0); }

  /** Viewer-element pixel -> level-0 image pixel (x, y). */
  toImage(px: number, py: number): [number, number] {
    const item = this.items.volume ?? this.osd.world.getItemAt(0);
    const p = item.viewerElementToImageCoordinates(new OpenSeadragon.Point(px, py));
    return [p.x, p.y];
  }

  /** Level-0 image pixel -> viewer-element pixel. */
  toScreen(x: number, y: number): [number, number] {
    const item = this.items.volume ?? this.osd.world.getItemAt(0);
    const p = item.imageToViewerElementCoordinates(new OpenSeadragon.Point(x, y));
    return [p.x, p.y];
  }

  /** Centres the view on a level-0 image pixel; zooms in to at least 1 image px per screen px. */
  centerOn(x: number, y: number): void {
    const item = this.items.volume ?? this.osd.world.getItemAt(0);
    const vp = this.osd.viewport;
    vp.panTo(item.imageToViewportCoordinates(new OpenSeadragon.Point(x, y)));
    vp.zoomTo(Math.max(vp.getZoom(), item.imageToViewportZoom(1)));
  }

  ready(): boolean { return !!(this.items.volume ?? this.osd.world.getItemAt(0)); }

  /** How many level-0 image pixels one screen pixel spans right now. */
  imagePxPerScreenPx(): number {
    const [ax] = this.toImage(0, 0);
    const [bx] = this.toImage(100, 0);
    return Math.abs(bx - ax) / 100;
  }

  getViewState(): { x: number; y: number; z: number } {
    const c = this.osd.viewport.getCenter();
    return { x: +c.x.toFixed(5), y: +c.y.toFixed(5), z: +this.osd.viewport.getZoom().toFixed(4) };
  }

  setViewState(s: { x: number; y: number; z: number }): void {
    this.osd.viewport.panTo(new OpenSeadragon.Point(s.x, s.y), true);
    this.osd.viewport.zoomTo(s.z, undefined, true);
  }
}
