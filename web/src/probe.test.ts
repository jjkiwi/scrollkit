import { describe, expect, it } from "vitest";
import { profileGeometry, layerAtX } from "./probe";

describe("depth probe chart", () => {
  const layers = Array.from({ length: 33 }, (_, i) => 100 + i);
  it("puts the segment layers on the x axis, and offset k where layer 16+k is", () => {
    const g = profileGeometry(layers, { offsets: [-60, 0, 60], values: [50, 150, 250] }, 400, 100);
    const xLayer16 = g.layers[16][0];
    const xOffset0 = g.deep[1][0];
    expect(xOffset0).toBeCloseTo(xLayer16, 5);
    expect(g.deep[0][0]).toBeCloseTo(0, 5);          // offset -60 = layer -44 = left edge
    expect(g.deep[2][0]).toBeCloseTo(400, 5);        // offset +60 = layer 76 = right edge
  });
  it("leaves gaps where there is no data and maps the chart back to a layer", () => {
    const withGap = layers.map((v, i) => (i === 3 ? null : v));
    const g = profileGeometry(withGap, null, 330, 100);
    expect(g.layers[3]).toBeNull();
    expect(layerAtX(g.layers[20]![0], g)).toBe(20);
  });
});

describe("depth probe with a surface volume that is not 33 layers deep", () => {
  it("draws offset 0 at the middle layer (where the mesh is), not at 16", () => {
    const layers = Array.from({ length: 65 }, (_, i) => i);
    const g = profileGeometry(layers, { offsets: [0], values: [10] }, 600, 100);
    expect(g.deep[0]![0]).toBeCloseTo(g.layers[32]![0], 5);
  });
});
