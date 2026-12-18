/** A slow request started for one segment must not be applied after the user switched to another. */
export function resultStillCurrent(startedFor: string, current: string): boolean {
  return startedFor === current;
}
