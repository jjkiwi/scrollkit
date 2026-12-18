# scrollkit: reading methods beyond manual labelling — design

Date: 2026-12-18. Approved by the user in conversation ("Akceptuję") for features 1–5 in build order 2 → 5 → 1 → 3 → 4.

## Intent

The user hunts for letters in PHerc0172 for a Vesuvius Challenge Progress Prize. Manual reading is blocked by two
things seen in practice: papyrus fibres form straight horizontal/vertical strokes that look like Τ, Π, Γ, and the
published ink predictions are blobs spread over the whole sheet. These features attack that with methods other than
segmentation and hand labelling, all on data already in the open S3 bucket.

## Goals

1. **Fibre filter** — suppress the fibre grid in the scan image so diagonal strokes and curves stand out.
2. **Model voting** — combine all published ink predictions of a segment into an *agreement* and a *dispute* overlay.
3. **Scan comparison** — difference of the 2024 and 2026 scans of the same segment, plus instant blink between them.
4. **Deep view + mirror** — read the scroll's 3D volume along the segment surface beyond the 33 layers (to the
   neighbouring wrap) and flip the view to read mirrored offset ink.
5. **Text-line mode** (the user's idea) — find text lines from prediction density; treat the space between lines
   as known background; keep only the strongest hits inside lines that beat the local background; offer interline
   bands as automatic not-ink labels and as the background a learned fibre filter subtracts.

## Non-goals

- Training any model (February), letter recognition (March), new segmentation.
- Physical imaging methods (XRF etc.).

## Anti-goals

- Anything that looks like ink without saying it is a derived view: every new overlay is labelled as computed
  ("agreement of 4 models", "line mode"), never as ground truth.
- Silently writing labels: automatic not-ink is opt-in, separable from hand labels, and never overrides a hand ink label.

## Constraints

- Python server does all computation (same code locally, on a VM, in Colab); the browser only shows tiles.
- Cache limit stays a setting (user runs 20 GB); new derived data is registered in the existing LRU cache.
- Laptop: 16 GB RAM, i5, no CUDA. Nothing loads a full-resolution map into RAM at once; work per tile or at a
  reduced pyramid level.
- No new heavy dependencies: numpy FFT is enough; no scipy (not installed).
- Existing tests, label formats and export formats stay compatible.

## Facts checked on real data (PHerc0172, segment 20250917143559-w062…flatboi)

- Two surface volumes, `7.91um-53keV-volume-20241024131838` and `…-20261206143101`, both 33×12600×13740 and
  pixel-aligned (best correlation 0.855 at shift 0,0). Same energy; 2026 is a different reconstruction
  (`vctomo-pag80`, Paganin). Differences are reconstruction differences, not a second X-ray colour.
- Four predictions: 2 models (july_retreat, november19) × 2 volumes, `tile64-stride16` TIFFs of ~40 MB.
- Meshes `mesh/<seg>-on-<volid>-7.91um.tifxyz` with `scale [0.05, 0.05]` (grid 1/20 of surface pixels), one per
  volume id, coordinates in that scroll volume's voxels; scroll volumes `PHerc0172/volumes/<volid>-7.910um-…-masked.zarr`
  (OME-Zarr, 128³ chunks, levels 0–5).
- Spike on the ds8 preview of november19: mean prediction 82 in line bands vs 61 between lines; local
  98th-percentile interline threshold kept 3.2 % of pixels vs 11.6 % above 128, removing most interline noise.
  Strip-wise line finding fragments; lines must be tracked as continuous curves.

## Approaches considered

- **Server-side computation, browser shows tiles (chosen).** Works in Colab/VM unchanged, numpy available, one code
  path for export and later training.
- Browser-side (WebGL/canvas filters): instant sliders, but FFT and 3D sampling in the browser duplicate logic that
  training needs in Python, and OpenSeadragon tiles make cross-tile filters seam.
- Precompute whole-segment derived volumes: simplest tiles, but GBs per segment against the cache limit.

## Design

### 2. Model voting
- Two virtual entries in the prediction list: **"All models: agreement"** and **"All models: dispute"**.
- A tile reads the same tile from every prediction of the segment (existing `PredictionOverlay` pyramids; all four
  maps are on the surface grid).
- Agreement: count of maps ≥ threshold → colour from pale (1 of N) to strong (N of N). Dispute: pixels where some but
  not all maps are ≥ threshold, magenta, alpha by how evenly split.
- The mean of all maps ("consensus map") is the input of feature 5.

### 5. Text-line mode
- **Line model** per segment, computed on demand at pyramid level 3 (1/8) from the consensus map and cached as JSON:
  expected line period from the autocorrelation of the row profile; peaks found per overlapping strip; peaks linked
  across strips into continuous polylines (nearest peak within a slope limit, gaps bridged); output polylines in
  level-0 pixels plus band half-height (default 0.30 × period).
- **"Detect text lines"** button adds the polylines to the reading aids as guide lines the user can delete/redraw.
  Toggle to shade bands.
- **Overlay "Lines: strongest hits"**: local background threshold = q-quantile (slider, default 98 %) of consensus
  values in interline pixels around each place (computed at level 3, upsampled); show consensus pixels inside bands
  above it.
- **Automatic not-ink**: checkbox "use space between lines as not-ink in export". Stored in `annotations.json`;
  export adds the central part of interline gaps to `notink` except where the user painted ink. Hand labels files
  are not touched.

### 1. Fibre filter
- Volume tiles get `fiber=<0..100>` (strength) and `fibermode=axes|learned`.
- Tile read with a margin (64 px at the tile's level), FFT, gain applied, inverse, crop → no seams.
- `axes`: attenuate a narrow wedge around the horizontal and vertical frequency axes outside a low-frequency radius.
- `learned` (needs the line model): background power spectrum averaged from interline patches near the tile;
  spectral subtraction `gain = clip(1 − s·P_bg/P_tile, floor, 1)`.
- Panel: switch + strength slider + mode select in Contrast.

### 3. Scan comparison
- Projection "difference vs other scan" (`mode=diff&other=<volume>`): both layers normalised by per-volume
  statistics computed once at a low level (no per-tile normalisation → no seams), shown as 128 + k·(a − b).
- Key **B** blinks between the two scans at the same place and layer (both kept loaded, opacity swap → instant).
- Offered only when the segment has another surface volume of the same shape.

### 4. Deep view + mirror
- "Read from 3D scan" offset slider −60…+60 voxels (≈ ±0.47 mm), 0 = surface.
- A tile maps each output pixel through the mesh (bilinear in the 1/20 grid), adds offset × unit normal (cross
  product of mesh gradients), and samples the scroll volume at the matching pyramid level (nearest voxel), reading
  only the chunks the tile touches (through the existing cache).
- Normal sign and layer correspondence are fixed by checking on real data that offset k matches surface layer
  16 + k (online test).
- Only for volumes with a mesh and a readable scroll volume; otherwise the control is disabled with a reason.
- **Mirror (M)**: horizontal flip of the whole view (OpenSeadragon flip); labels/aids follow.

## Left to the builder

Exact colour ramps, slider ranges inside the stated ones, caching keys, how many interline patches feed the
learned spectrum, line-linking tolerances — tune on PHerc0172 and pin with tests.
