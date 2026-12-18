/** Entries of the ink-prediction select: combined views first, then published maps with short labels. */
export interface PredOption { value: string; label: string; title: string; }

const VIRTUAL_LABELS: Record<string, string> = {
  "@agree": "All models: agreement",
  "@dispute": "All models: dispute",
  "@lines": "Lines: strongest hits",
};

export function shortPredLabel(name: string): string {
  const scan = /volume-(\d{14})/.exec(name);
  const model = /timesformer_[a-z0-9]+_([a-z0-9_]+?)-tile/i.exec(name) ?? /\d{14}-([a-z][a-z0-9_]*)/i.exec(name);
  return scan && model ? `scan ${scan[1]} · ${model[1].replace(/^scroll\d+_/, "")}` : name;
}

export function predOptions(list: { name: string }[], virtual: string[]): PredOption[] {
  return [
    ...virtual.map((v) => ({ value: v, label: VIRTUAL_LABELS[v] ?? v, title: "Computed from all published predictions" })),
    ...list.map((p) => ({ value: p.name, label: shortPredLabel(p.name), title: p.name })),
  ];
}
