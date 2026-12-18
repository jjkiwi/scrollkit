/** Ink labels belong to the segment surface. Away from it (deep view, offset != 0) the ink seen may be on the
 * neighbouring wrap, so painting is refused there; reading aids (pins, lines, templates) still work. */
export function paintBlockReason(deep: number | null): string | null {
  return deep ? "Labels are only painted on the segment surface: set the 3D offset to 0 to paint." : null;
}

/** Layer recorded with a stroke: in the deep view at offset 0 the image is the middle surface layer. */
export function strokeLayer(view: { layer: number; deep: number | null }, depth: number): number {
  return view.deep === null ? view.layer : Math.floor(depth / 2);
}
