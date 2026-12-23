import { afterEach, describe, expect, it, vi } from "vitest";
import { Panel, type PanelEvents } from "./panel";

/** Just enough of a page for the panel: every element it asks for exists. */
function fakePanel(events: Partial<PanelEvents>) {
  const made = new Map<string, Record<string, unknown>>();
  const element = (sel: string) => {
    if (!made.has(sel)) made.set(sel, {
      value: "", checked: true, textContent: "", addEventListener: () => undefined, replaceChildren: () => undefined,
      add: () => undefined, classList: { toggle: () => undefined }, dataset: {},
    });
    return made.get(sel);
  };
  vi.stubGlobal("Option", class { title = ""; constructor(readonly text: string, readonly value: string) {} });
  const root = { innerHTML: "", querySelector: element, querySelectorAll: () => [] } as unknown as HTMLElement;
  return new Panel(root, { tool: () => undefined, ...events } as PanelEvents);
}

afterEach(() => vi.unstubAllGlobals());

describe("Panel.setPredictions", () => {
  it("does not ask for the overlay: the segment it belongs to is not open yet", () => {
    const pred = vi.fn();
    const panel = fakePanel({ pred });
    panel.setPredictions([{ name: "p.tif", path: "p.tif", volume_hint: null }], "p.tif");
    expect(panel.state.pred.name).toBe("p.tif");   // the viewer reads this when it opens the segment
    expect(pred).not.toHaveBeenCalled();
  });
});
