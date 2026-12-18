import { describe, expect, it } from "vitest";
import { resultStillCurrent } from "./stale";

describe("resultStillCurrent", () => {
  it("drops a slow result when the user switched segment meanwhile (review #1)", () => {
    expect(resultStillCurrent("S/a/v", "S/b/v")).toBe(false);
    expect(resultStillCurrent("S/a/v", "S/a/v")).toBe(true);
  });
});
