import { afterEach, describe, expect, it, vi } from "vitest";
import { api, HttpError } from "./api";

afterEach(() => vi.unstubAllGlobals());

describe("api errors", () => {
  it("carry the HTTP status even when the server sends a detail message", async () => {
    vi.stubGlobal("fetch", async () => new Response(JSON.stringify({ detail: "Not Found" }), { status: 404, statusText: "Not Found" }));
    const err = await api.annotations("a/b/c").catch((e) => e);
    expect(err).toBeInstanceOf(HttpError);
    expect(err.status).toBe(404);
    expect(err.message).toBe("Not Found");
  });
});
