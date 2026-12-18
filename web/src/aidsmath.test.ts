import { describe, expect, it } from "vitest";
import { mmToImagePx, polylineToGuides, nearestAid, parallelLines, scaleBar } from "./aidsmath";

describe("mmToImagePx", () => {
  it("converts millimetres to level-0 pixels of a 7.91 um scan", () => {
    expect(mmToImagePx(2.5, 7.91)).toBeCloseTo(316.06, 1);
    expect(mmToImagePx(1, 2.399)).toBeCloseTo(416.84, 1);
  });
});

describe("parallelLines", () => {
  const line = { id: "a", x0: 0, y0: 100, x1: 1000, y1: 100 };
  it("adds lines on both sides at the given spacing", () => {
    let n = 0;
    const out = parallelLines(line, 580, 2, () => `p${n++}`);
    expect(out.map((l) => l.y0).sort((a, b) => a - b)).toEqual([-1060, -480, 680, 1260]);
    expect(out.every((l) => l.x0 === 0 && l.x1 === 1000 && l.y0 === l.y1)).toBe(true);
    expect(new Set(out.map((l) => l.id)).size).toBe(4);
  });
  it("follows a slanted line along its normal", () => {
    const slanted = { id: "b", x0: 0, y0: 0, x1: 300, y1: 400 }; // direction (0.6, 0.8), normal (-0.8, 0.6)
    const [first] = parallelLines(slanted, 100, 1, () => "x");
    const d = Math.abs(first.x0 * 0.8 - first.y0 * 0.6);
    expect(d).toBeCloseTo(100, 6);
  });
  it("returns nothing for a zero-length line", () => {
    expect(parallelLines({ id: "z", x0: 5, y0: 5, x1: 5, y1: 5 }, 100, 3, () => "x")).toEqual([]);
  });
});

describe("scaleBar", () => {
  it("picks a round length that is 40..180 screen px long", () => {
    // 1 mm = 126.4 image px; at 1 image px per screen px a 1 mm bar is 126 px
    expect(scaleBar(1, 7.91)).toEqual({ mm: 1, screenPx: expect.closeTo(126.4, 0) });
    // zoomed far out: 20 image px per screen px -> 1 mm is 6 px, 20 mm is 126 px
    expect(scaleBar(20, 7.91).mm).toBe(20);
    // zoomed in: 0.1 image px per screen px -> 0.1 mm is 126 px
    expect(scaleBar(0.1, 7.91).mm).toBe(0.1);
  });
});

describe("nearestAid", () => {
  const doc = {
    stamps: [{ id: "s", x: 100, y: 100, letter: "Τ", height_mm: 2.5, note: "" }],
    lines: [{ id: "l", x0: 0, y0: 500, x1: 1000, y1: 500 }],
    pins: [{ id: "p", x: 800, y: 100, layer: 16, note: "" }],
  };
  it("finds a stamp near its centre and a line near any point of it", () => {
    expect(nearestAid(doc, 105, 98, 20)).toBe("s");
    expect(nearestAid(doc, 700, 510, 20)).toBe("l");
  });
  it("finds a place pin", () => {
    expect(nearestAid(doc, 810, 95, 20)).toBe("p");
  });
  it("ignores points beyond the line's ends and far away", () => {
    expect(nearestAid(doc, 1100, 500, 20)).toBeNull();
    expect(nearestAid(doc, 300, 300, 20)).toBeNull();
  });
});

describe("polylineToGuides", () => {
  it("turns an n-point polyline into n-1 guide lines with fresh ids", () => {
    let i = 0;
    const g = polylineToGuides([[0, 10], [100, 12], [200, 11], [300, 15]], () => `id${i++}`);
    expect(g).toEqual([
      { id: "id0", x0: 0, y0: 10, x1: 100, y1: 12 },
      { id: "id1", x0: 100, y0: 12, x1: 200, y1: 11 },
      { id: "id2", x0: 200, y0: 11, x1: 300, y1: 15 },
    ]);
  });
  it("ignores a single point", () => {
    expect(polylineToGuides([[5, 5]], () => "x")).toEqual([]);
  });
});
