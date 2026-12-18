/** OpenSeadragon's built-in keys F (flip) and R (rotate) clash with the app's F (fibre filter) and would
 * rotate the view under the brush; the app mirrors with M instead. Panning/zoom keys stay. */
const BLOCKED = new Set(["f", "r"]);

export function blockOsdKey(e: { originalEvent: { key?: string }; preventDefaultAction: boolean }): void {
  if (BLOCKED.has((e.originalEvent.key ?? "").toLowerCase())) e.preventDefaultAction = true;
}
