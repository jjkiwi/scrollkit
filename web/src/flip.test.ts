import { describe, expect, it } from "vitest";
import { mirrorX } from "./flip";

describe("mirrorX", () => {
  it("maps a screen x to its mirror image across the viewer when the view is mirrored", () => {
    expect(mirrorX(600, 620, true)).toBe(20);
    expect(mirrorX(20, 620, true)).toBe(600);
  });
  it("is the identity when the view is not mirrored", () => {
    expect(mirrorX(600, 620, false)).toBe(600);
  });
});
