import { readFileSync } from "node:fs";
import { describe, expect, it } from "vitest";
import { PANEL_HTML } from "./panel";
import { voxelFromName } from "./aidsmath";

describe("page markup", () => {
  it("never reuses an element id between index.html and the panel", () => {
    const page = readFileSync(new URL("../index.html", import.meta.url), "utf-8") + PANEL_HTML;
    const ids = [...page.matchAll(/\bid="([^"]+)"/g)].map((m) => m[1]);
    const dupes = ids.filter((id, i) => ids.indexOf(id) !== i);
    expect(dupes).toEqual([]);
  });
});

describe("voxelFromName", () => {
  it("reads the voxel size from a surface volume name", () => {
    expect(voxelFromName("7.91um-53keV-volume-20241024131838")).toBe(7.91);
    expect(voxelFromName("2.399um-0.22m-78keV-volume-20251217075048")).toBe(2.399);
    expect(voxelFromName("volume-without-size")).toBeNull();
  });
});
