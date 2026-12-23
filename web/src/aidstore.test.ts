import { describe, expect, it } from "vitest";
import { AidStore } from "./aidstore";
import type { Annotations, AnnotationsEdit, Pin } from "./api";

const pin = (id: string): Pin => ({ id, x: 1, y: 2, layer: 3, note: "" });
const line = (id: string) => ({ id, x0: 0, y0: 0, x1: 9, y1: 0 });
const ids = (l: { id: string }[]) => l.map((i) => i.id).sort();

/** Keeps items by id, like the server; `down` makes every request fail, `hold` delays the next answer. */
class FakeServer {
  pins = new Map<string, Pin>();
  lines = new Map<string, ReturnType<typeof line>>();
  auto = false;
  down = false;
  edits: AnnotationsEdit[] = [];
  hold: Promise<void> | null = null;

  private answer(): Annotations {
    return structuredClone({ stamps: [], lines: [...this.lines.values()], pins: [...this.pins.values()], auto_notink: this.auto });
  }
  annotations = async (_base: string) => { if (this.down) throw new Error("offline"); return this.answer(); };
  editAnnotations = async (_base: string, e: AnnotationsEdit) => {
    if (this.down) throw new Error("offline");
    this.edits.push(structuredClone(e));
    for (const id of e.delete ?? []) { this.pins.delete(id); this.lines.delete(id); }
    for (const p of e.pins ?? []) this.pins.set(p.id, p);
    for (const l of e.lines ?? []) this.lines.set(l.id, l);
    if (e.auto_notink !== undefined) this.auto = e.auto_notink;
    const a = this.answer();
    const wait = this.hold;
    this.hold = null;
    await wait;
    return a;
  };
}

/** A browser tab: a store plus the document on its screen. */
async function openTab(server: FakeServer) {
  const store = new AidStore(server);
  const tab = {
    store,
    doc: await store.load("a"),
    save: async (change: (d: Annotations) => void) => { change(tab.doc); tab.doc = await store.save("a", tab.doc); },
  };
  return tab;
}

describe("AidStore", () => {
  it("keeps the pins of both tabs", async () => {
    const server = new FakeServer();
    const one = await openTab(server), two = await openTab(server);
    await one.save((d) => d.pins.push(pin("from one")));
    await two.save((d) => d.pins.push(pin("from two")));
    expect(ids([...server.pins.values()])).toEqual(["from one", "from two"]);
    expect(ids(two.doc.pins)).toEqual(["from one", "from two"]);   // and the older tab now shows both
  });

  it("does not bring back what another tab deleted", async () => {
    const server = new FakeServer();
    server.pins.set("x", pin("x"));
    const one = await openTab(server), two = await openTab(server);
    await one.save((d) => { d.pins = []; });
    await two.save((d) => d.pins.push(pin("new")));
    expect(ids([...server.pins.values()])).toEqual(["new"]);
    expect(ids(two.doc.pins)).toEqual(["new"]);
  });

  it("clears only the aids this tab has shown", async () => {
    const server = new FakeServer();
    server.lines.set("seen", line("seen"));
    server.pins.set("p", pin("p"));
    const tab = await openTab(server);
    server.lines.set("unseen", line("unseen"));
    await tab.save((d) => { d.lines = []; });
    expect([...server.lines.keys()]).toEqual(["unseen"]);
    expect(ids(tab.doc.lines)).toEqual(["unseen"]);
    expect([...server.pins.keys()]).toEqual(["p"]);
  });

  it("sends only the change, and nothing when there is none", async () => {
    const server = new FakeServer();
    server.pins.set("old", pin("old"));
    const tab = await openTab(server);
    await tab.save(() => undefined);
    expect(server.edits).toEqual([]);
    await tab.save((d) => d.pins.push(pin("new")));
    await tab.save((d) => { d.auto_notink = true; });
    expect(server.edits).toEqual([{ pins: [pin("new")] }, { auto_notink: true }]);
  });

  it("keeps a change made while another one is being saved", async () => {
    const server = new FakeServer();
    const tab = await openTab(server);
    server.pins.set("other", pin("other"));
    let release = () => {};
    server.hold = new Promise((r) => { release = r; });
    const doc = tab.doc;
    doc.pins.push(pin("1"));
    const first = tab.store.save("a", doc);
    await Promise.resolve();
    doc.pins.push(pin("2"));
    const second = tab.store.save("a", doc);
    release();
    expect(ids((await first).pins)).toEqual(["1", "2", "other"]);
    expect(ids((await second).pins)).toEqual(["1", "2", "other"]);
    expect(ids([...server.pins.values()])).toEqual(["1", "2", "other"]);
  });

  it("sends a change that failed together with the next one", async () => {
    const server = new FakeServer();
    server.pins.set("old", pin("old"));
    const tab = await openTab(server);
    server.down = true;
    await expect(tab.save((d) => { d.pins = [pin("lost?")]; })).rejects.toThrow("offline");
    server.down = false;
    await tab.save((d) => d.pins.push(pin("next")));
    expect(ids([...server.pins.values()])).toEqual(["lost?", "next"]);
  });

  it("still has an unsaved change after switching to another segment and back", async () => {
    const server = new FakeServer();
    const tab = await openTab(server);
    server.down = true;
    await expect(tab.save((d) => d.pins.push(pin("mine")))).rejects.toThrow();
    server.down = false;
    server.pins.set("other", pin("other"));
    expect(ids(tab.store.known("a").pins)).toEqual(["mine"]);
    const doc = await tab.store.load("a");
    expect(ids(doc.pins)).toEqual(["mine", "other"]);
    await tab.store.save("a", doc);
    expect(ids([...server.pins.values()])).toEqual(["mine", "other"]);
  });

  it("deletes nothing when a pin is placed before the saved aids have arrived", async () => {
    const server = new FakeServer();
    server.pins.set("old", pin("old"));
    const store = new AidStore(server);
    const doc = store.known("a");
    doc.pins.push(pin("early"));
    const loading = store.load("a");
    await store.save("a", doc);
    await loading;
    expect(ids([...server.pins.values()])).toEqual(["early", "old"]);
    expect(ids(store.known("a").pins)).toEqual(["early", "old"]);
  });
});
