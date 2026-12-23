import type { Annotations, AnnotationsEdit } from "./api";

type Kind = "stamps" | "lines" | "pins";
type Item = { id: string };
const KINDS: Kind[] = ["stamps", "lines", "pins"];
const empty = (): Annotations => ({ stamps: [], lines: [], pins: [] });

/** What turns `before` into `after`; null when nothing changed. */
export function changes(before: Annotations, after: Annotations): AnnotationsEdit | null {
  const out: Record<string, unknown> = {};
  const gone: string[] = [];
  for (const k of KINDS) {
    const old = new Map((before[k] as Item[]).map((i) => [i.id, JSON.stringify(i)]));
    const put = (after[k] as Item[]).filter((i) => old.get(i.id) !== JSON.stringify(i));
    if (put.length) out[k] = put;
    const kept = new Set((after[k] as Item[]).map((i) => i.id));
    gone.push(...[...old.keys()].filter((id) => !kept.has(id)));
  }
  if (gone.length) out.delete = gone;
  if (after.auto_notink !== undefined && after.auto_notink !== !!before.auto_notink) out.auto_notink = after.auto_notink;
  return Object.keys(out).length ? out as AnnotationsEdit : null;
}

/** `doc` with an edit applied, the way the server does it. */
function applied(doc: Annotations, edit: AnnotationsEdit | null): Annotations {
  const out = structuredClone(doc);
  if (!edit) return out;
  const gone = new Set(edit.delete ?? []);
  for (const k of KINDS) {
    const items = new Map((out[k] as Item[]).filter((i) => !gone.has(i.id)).map((i) => [i.id, i]));
    for (const i of (edit[k] ?? []) as Item[]) items.set(i.id, i);
    (out[k] as Item[]) = [...items.values()];
  }
  if (edit.auto_notink !== undefined) out.auto_notink = edit.auto_notink;
  return out;
}

interface Net {
  annotations(base: string): Promise<Annotations>;
  editAnnotations(base: string, edit: AnnotationsEdit): Promise<Annotations>;
}
/** `seen`: the newest answer of the server; `doc`: the same plus what this tab has not saved yet. */
interface Entry { seen: Annotations; doc: Annotations; queue: Promise<unknown>; }

/**
 * Saves the reading aids of each segment as changes, never as a whole document: another tab may have
 * added or deleted aids since this one last looked. Every answer brings this tab up to date.
 * A change that could not be sent stays in the difference between `seen` and `doc` and goes with the next one.
 */
export class AidStore {
  private entries = new Map<string, Entry>();

  constructor(private net: Net) {}

  private entry(base: string): Entry {
    let e = this.entries.get(base);
    if (!e) this.entries.set(base, e = { seen: empty(), doc: empty(), queue: Promise.resolve() });
    return e;
  }

  /** One request at a time per segment, so an older answer never replaces a newer one. */
  private queued<T>(e: Entry, task: () => Promise<T>): Promise<T> {
    const p = e.queue.then(task);
    e.queue = p.catch(() => undefined);
    return p;
  }

  /** What this tab knows without asking the server (empty for a segment it has not opened). */
  known(base: string): Annotations { return structuredClone(this.entry(base).doc); }

  load(base: string): Promise<Annotations> {
    const e = this.entry(base);
    return this.queued(e, async () => {
      const answer = await this.net.annotations(base);
      e.doc = applied(answer, changes(e.seen, e.doc));
      e.seen = answer;
      return structuredClone(e.doc);
    });
  }

  /** Saves the document on screen; resolves to the document to show from now on. */
  save(base: string, doc: Annotations): Promise<Annotations> {
    const e = this.entry(base);
    e.doc = structuredClone(doc);
    return this.queued(e, async () => {
      const sent = e.doc;
      const edit = changes(e.seen, sent);
      if (edit) {
        const answer = await this.net.editAnnotations(base, edit);
        e.doc = applied(answer, changes(sent, e.doc));   // e.doc may have changed while the request was out
        e.seen = answer;
      }
      return structuredClone(e.doc);
    });
  }
}
