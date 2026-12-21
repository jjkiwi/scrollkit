/** Model panel: Colab training runs read from the shared Drive folder. */

export interface Score { f05: number; prauc?: number; }
export interface UncertainPlace { x: number; y: number; layer: number; p: number; why: string; }
export interface RunSummary {
  id: string; created: string; labels_used: Record<string, { ink?: number; notink?: number }>;
  val: { f1?: number | null } | null; heldout: Score | null; base_heldout: Score | null;
  heldout_segment?: string | null; has_prediction: boolean; uncertain: UncertainPlace[];
}
export interface DriveStatus { enabled: boolean; last_sync?: number | null; copied?: number; error?: string | null; }

/** Held-out score of a run next to the base model's, e.g. "base 0.41 → 0.44 ▲". */
export function formatScore(base: Score | null, run: Score | null): string {
  if (!run) return "—";
  const r = run.f05.toFixed(2);
  if (!base) return r;
  const b = base.f05.toFixed(2);
  const arrow = r > b ? "▲" : r < b ? "▼" : "=";
  return `base ${b} → ${r} ${arrow}`;
}

/** One line about the label mirror; `now` in seconds (like the server's last_sync). */
export function syncText(s: DriveStatus, now: number): string {
  if (!s.enabled) return "Drive not set (see README)";
  if (s.error) return `Drive error: ${s.error}`;
  if (s.last_sync == null) return "labels not synced yet";
  const age = Math.max(0, Math.round(now - s.last_sync));
  return age < 120 ? `labels synced ${age} s ago` : `labels synced ${Math.round(age / 60)} min ago`;
}

export function labelsUsedText(r: RunSummary): string {
  let ink = 0, notink = 0;
  for (const v of Object.values(r.labels_used ?? {})) { ink += v.ink ?? 0; notink += v.notink ?? 0; }
  return ink || notink ? `${ink} ink / ${notink} not-ink px` : "";
}
