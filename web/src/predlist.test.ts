import { describe, expect, it } from "vitest";
import { predOptions } from "./predlist";

const long = "PHerc0172-20250917143559-7.91um-53keV-volume-20241024131838-20251222202946-timesformer_scroll5_november19-tile64-stride16.tif";

describe("predOptions", () => {
  it("puts combined views first with readable labels", () => {
    const o = predOptions([{ name: long }], ["@agree", "@dispute"]);
    expect(o.map((x) => x.value)).toEqual(["@agree", "@dispute", long]);
    expect(o[0].label).toBe("All models: agreement");
    expect(o[1].label).toBe("All models: dispute");
  });
  it("shortens a published map name to its scan and model", () => {
    expect(predOptions([{ name: long }], [])[0].label).toBe("scan 20241024131838 · november19");
  });
  it("keeps unknown names as they are", () => {
    expect(predOptions([{ name: "p.tif" }], [])[0].label).toBe("p.tif");
  });
});
