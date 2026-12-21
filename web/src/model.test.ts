import { describe, expect, it } from "vitest";
import { formatScore, syncText } from "./model";

describe("formatScore", () => {
  it("shows a rise", () => expect(formatScore({ f05: 0.41 }, { f05: 0.44 })).toBe("base 0.41 → 0.44 ▲"));
  it("shows a drop", () => expect(formatScore({ f05: 0.41 }, { f05: 0.38 })).toBe("base 0.41 → 0.38 ▼"));
  it("shows no change", () => expect(formatScore({ f05: 0.41 }, { f05: 0.41 })).toBe("base 0.41 → 0.41 ="));
  it("handles missing scores", () => {
    expect(formatScore(null, null)).toBe("—");
    expect(formatScore(null, { f05: 0.5 })).toBe("0.50");
  });
});

describe("syncText", () => {
  const now = 1_000_000;
  it("says Drive is not set", () => expect(syncText({ enabled: false }, now)).toBe("Drive not set (see README)"));
  it("reports an error", () =>
    expect(syncText({ enabled: true, last_sync: now - 5, copied: 0, error: "OSError: gone" }, now)).toBe("Drive error: OSError: gone"));
  it("counts seconds and minutes", () => {
    expect(syncText({ enabled: true, last_sync: now - 12, copied: 3, error: null }, now)).toBe("labels synced 12 s ago");
    expect(syncText({ enabled: true, last_sync: now - 185, copied: 0, error: null }, now)).toBe("labels synced 3 min ago");
  });
  it("waits for the first sync", () =>
    expect(syncText({ enabled: true, last_sync: null, copied: 0, error: null }, now)).toBe("labels not synced yet"));
});
