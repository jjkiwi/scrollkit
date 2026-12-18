import { describe, expect, it } from "vitest";
import { paintBlockReason, strokeLayer } from "./deepview";

describe("deep view and labels", () => {
  it("blocks ink labels away from the segment surface (may be a neighbouring wrap)", () => {
    expect(paintBlockReason(null)).toBeNull();
    expect(paintBlockReason(0)).toBeNull();
    expect(paintBlockReason(12)).toMatch(/offset/);
  });
  it("records the layer that was actually looked at", () => {
    expect(strokeLayer({ layer: 5, deep: null }, 33)).toBe(5);
    expect(strokeLayer({ layer: 5, deep: 0 }, 33)).toBe(16);   // offset 0 = the middle surface layer
  });
});
