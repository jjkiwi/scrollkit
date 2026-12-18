/** OpenSeadragon's TiledImage coordinate helpers ignore viewport flip; screen x must be mirrored by hand. */
export function mirrorX(px: number, width: number, flipped: boolean): number {
  return flipped ? width - px : px;
}
