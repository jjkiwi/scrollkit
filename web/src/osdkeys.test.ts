import { describe, expect, it } from "vitest";
import { blockOsdKey } from "./osdkeys";

describe("blockOsdKey", () => {
  it("stops OpenSeadragon's own flip and rotate keys (they clash with F and break brush coordinates)", () => {
    for (const key of ["f", "F", "r", "R"]) {
      const e = { originalEvent: { key }, preventDefaultAction: false };
      blockOsdKey(e);
      expect(e.preventDefaultAction).toBe(true);
    }
  });
  it("leaves panning and zoom keys alone", () => {
    for (const key of ["w", "ArrowLeft", "+", "-", "0"]) {
      const e = { originalEvent: { key }, preventDefaultAction: false };
      blockOsdKey(e);
      expect(e.preventDefaultAction).toBe(false);
    }
  });
});
