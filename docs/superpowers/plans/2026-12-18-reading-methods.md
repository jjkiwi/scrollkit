# Reading methods (voting, text lines, fibre filter, scan diff, deep view) Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Add five reading aids to scrollkit that go beyond hand labelling: model voting, text-line mode, fibre filter, 2024/2026 scan comparison, and a deep view through the 3D scroll volume with mirroring.

**Architecture:** Each method is a numpy module in `src/scrollkit/` that the FastAPI server calls per 256 px tile (or once per segment at pyramid level 3 for the line model); the browser only requests new tile URLs and adds panel controls. Derived per-segment data (line model) is cached as small JSON; nothing loads a full-resolution map into RAM.

**Tech Stack:** Python 3.12, numpy (FFT), zarr 3, tifffile, FastAPI; TypeScript + Vite + OpenSeadragon 5, vitest.

**Spec:** `docs/superpowers/specs/2026-12-18-reading-methods-design.md`

## Global Constraints

- Build order 2 → 5 → 1 → 3 → 4 (tasks below follow it); each task leaves a working app and its own commit.
- No new runtime dependencies; no scipy (not installed). numpy FFT only.
- Tile size stays `TILE = 256`; level 0 = full resolution; every new tile is the same size as existing tiles.
- Nothing holds a full-resolution 12600×13740 map in memory; whole-segment work runs at pyramid level 3.
- New views are labelled as computed in the UI ("All models: agreement", "Lines: strongest hits", …).
- Hand-label files are never modified by automatic not-ink; export merges, hand ink always wins.
- UI text in English like the existing panel; keyboard keys: **B** blink, **M** mirror (not used yet: check `main.ts`).
- Frontend build output is committed (`npm run build` in `web/` → `src/scrollkit/static`).
- Full suites stay green: `.venv/Scripts/python -m pytest -q` and `npm test` in `web/`.

## Review Focus

1. Tile seams: fibre filter, diff normalisation and line thresholds must not change at tile borders (test: two adjacent tiles vs one big render).
2. Pixels outside the segment (value 0) must not drag quantiles, means or spectra (test with a zero margin).
3. A segment with one prediction, no second scan, or no mesh: the controls disable with a reason, no 500 errors.
4. Invalid mesh points (`-1`/NaN in tifxyz) and offsets that leave the scroll volume render black, not crash.
5. Mirror and deep offset keep brush/aids coordinates correct (painting on a mirrored view lands on the right pixel).

---

### Task 1: Model voting

**Files:**
- Create: `src/scrollkit/consensus.py`
- Modify: `src/scrollkit/server/state.py`, `src/scrollkit/server/app.py`, `web/src/main.ts`, `web/src/panel.ts`
- Test: `tests/test_consensus.py`, `tests/test_server.py`

**Interfaces:**
- Consumes: `PredictionOverlay.tile(level, ty, tx) -> uint8[256,256]`, `AppState.prediction(...)`.
- Produces:
  - `consensus.stack(overlays: list[PredictionOverlay], level, ty, tx) -> uint8[N,256,256]`
  - `consensus.mean_map(stack) -> uint8[256,256]`
  - `consensus.agreement_rgba(stack, threshold) -> uint8[256,256,4]`
  - `consensus.dispute_rgba(stack, threshold) -> uint8[256,256,4]`
  - virtual prediction names `@agree`, `@dispute`, `@mean` accepted by the existing pred tile route;
  - `AppState.all_predictions(scroll, segment, volume) -> list[PredictionOverlay]`.
  - segment JSON gains `"virtual_predictions": ["@agree","@dispute"]` when the segment has ≥ 2 predictions.

- [ ] **Step 1: Failing tests** in `tests/test_consensus.py`:
  - `test_agreement_alpha_grows_with_votes`: 3 maps, pixel A ≥ thr in 3/3, B in 1/3, C in 0/3 → alpha(A) > alpha(B) > 0 = alpha(C).
  - `test_dispute_marks_only_split_pixels`: A (3/3) and C (0/3) transparent, B (1/3) and D (2/3) opaque.
  - `test_mean_map_is_rounded_mean`: maps 10, 20, 31 → 20.
  - In `tests/test_server.py` (FakeCatalog with two predictions): `test_virtual_prediction_tiles` → `@agree`, `@dispute` return 200 PNG; `@nope` → 404; segment JSON lists virtual predictions only when there are ≥ 2 maps.
- [ ] **Step 2: Run** `.venv/Scripts/python -m pytest tests/test_consensus.py tests/test_server.py -q` — Expected: FAIL (module missing / 404).
- [ ] **Step 3: Implement** `consensus.py`; in `app.pred_tile` route names starting with `@` to consensus; agreement colour = INK_RGB, alpha = 255·votes/N; dispute colour magenta (255,0,200), alpha = 255·(1 − |2·votes/N − 1|) for 0 < votes < N.
- [ ] **Step 4: Frontend**: prediction select lists "All models: agreement" / "All models: dispute" first when offered (value = `@agree`/`@dispute`); threshold slider applies to them.
- [ ] **Step 5: Run** both suites + `npm run build` — Expected: all pass, build ok.
- [ ] **Step 6: Commit** `"model voting: agreement and dispute overlays from all published predictions"`.

### Task 2: Line model (pure numpy)

**Files:**
- Create: `src/scrollkit/textlines.py`
- Test: `tests/test_textlines.py`

**Interfaces:**
- Produces:
  - `@dataclass LineModel(period: float, half: float, lines: list[list[tuple[float, float]]], scale: int)` — polylines as (x, y) in level-0 px; `scale` = level-0 px per analysed px (8).
  - `line_period(img: uint8[H,W], valid: bool[H,W]) -> float` (px of `img`), from the autocorrelation peak of the valid-weighted row profile, searched in 2–10 mm.
  - `find_lines(img, valid, scale=8, voxel_um=7.91) -> LineModel` — overlapping strips (width ≈ 1.6 × period), peaks per strip (min distance 0.7 × period), linked strip to strip to the nearest peak within 0.35 × period, chains shorter than 3 strips dropped, half = 0.30 × period.
  - `band_masks(model, shape, scale) -> (band: bool[H,W], inter: bool[H,W])` at analysed resolution; `inter` = centre of gaps (distance ≥ 0.38 × period from every line), both & valid.
  - `background_threshold(img, inter, q=0.98, cell=150) -> float32[H,W]` — per cell, q-quantile of `img[inter]` in the 3×3 cell neighbourhood (≥ 500 samples, else 255).
  - `to_json(model) -> dict`, `from_json(d) -> LineModel`.

- [ ] **Step 1: Failing tests**:
  - `test_period_of_synthetic_lines`: rows of blobs every 73 px, noise elsewhere → `line_period` within ±3 px of 73.
  - `test_lines_are_continuous_across_strips`: 6 slightly tilted lines (slope 0.02) across 1000 px → 6 polylines each spanning ≥ 90 % of the width, y error < 5 px.
  - `test_zero_margin_ignored`: same image with a 200 px zero border → same period ±3, no line inside the border.
  - `test_interline_excludes_bands`: no pixel is in both masks; band rows contain the line centres.
  - `test_background_threshold_tracks_local_noise`: noise level 40 left, 90 right → thresholds differ accordingly; cells without samples → 255.
  - `test_json_roundtrip`.
- [ ] **Step 2: Run** `.venv/Scripts/python -m pytest tests/test_textlines.py -q` — Expected: FAIL (module missing).
- [ ] **Step 3: Implement** `textlines.py` (numpy only; write a small 1-D gaussian smoother).
- [ ] **Step 4: Run** — Expected: PASS. Then a one-off check on the real ds8 november19 preview prints period ≈ 73 px and a line count in the 20s (not a test; note result in the ledger).
- [ ] **Step 5: Commit** `"text lines: period, continuous line tracking, band and background masks"`.

### Task 3: Text-line mode in server, UI and export

**Files:**
- Modify: `src/scrollkit/server/app.py`, `src/scrollkit/server/state.py`, `src/scrollkit/annotations.py`, `src/scrollkit/export.py`, `web/src/{api,main,panel,aids}.ts`
- Test: `tests/test_server.py`, `tests/test_export.py`, `web/src/aidsmath.test.ts`

**Interfaces:**
- Consumes: Task 1 `mean_map` over all predictions (level-3 tiles assembled), Task 2 functions.
- Produces:
  - `AppState.line_model(scroll, segment, volume) -> LineModel` — computed from the level-3 consensus mean, cached at `cache_dir/textlines/<scroll>/<segment>/<volume>.json`.
  - `GET /api/textlines/{s}/{g}/{v}` → `to_json(model)`; 409 with a reason if the segment has no predictions.
  - virtual prediction `@lines` with query `q` (0.90–0.999, default 0.98): mean map pixels inside bands above the upsampled background threshold, INK_RGB.
  - `Annotations.auto_notink: bool = False`.
  - `export.auto_notink_mask(model, r0, r1, width) -> bool[r1-r0, width]` (level-0 rows); export ORs it into `notink` where `ink == 0` when `auto_notink` is on.
  - Frontend: "Text lines" panel section: **Detect text lines** (adds polylines as `GuideLine` segments to aids), "shade bands" toggle, `q` slider for "Lines: strongest hits", checkbox "use space between lines as not-ink in export".

- [ ] **Step 1: Failing tests**:
  - server: `test_textlines_endpoint_returns_lines` (fake predictions with striped blobs) and `test_textlines_cached` (second call does not recompute: monkeypatch `find_lines` counter); `test_lines_overlay_hides_interline_noise` (noise pixel between lines transparent, strong pixel in a band opaque).
  - export: `test_auto_notink_never_overrides_hand_ink` and `test_auto_notink_off_by_default`.
  - vitest: `polylineToGuides` turns a 4-point polyline into 3 `GuideLine`s with fresh ids.
- [ ] **Step 2: Run** suites — Expected: FAIL.
- [ ] **Step 3: Implement** backend, then frontend (band shading drawn on the aids canvas from the model).
- [ ] **Step 4: Run** both suites + build — Expected: PASS.
- [ ] **Step 5: Commit** `"text-line mode: detect lines, strongest-hits overlay, interline as optional not-ink"`.

### Task 4: Fibre filter

**Files:**
- Create: `src/scrollkit/fibers.py`
- Modify: `src/scrollkit/volume.py`, `src/scrollkit/server/app.py`, `web/src/{viewer,panel,main}.ts`
- Test: `tests/test_fibers.py`, `tests/test_volume.py`

**Interfaces:**
- Produces:
  - `fibers.axes_gain(shape, strength: float, width_px=2, keep_radius_px=4) -> float32[H,W]` (FFT layout).
  - `fibers.learned_gain(tile_power, bg_power, strength, floor=0.15) -> float32`.
  - `fibers.filter_image(img: uint8, gain) -> uint8` (mean preserved, clipped).
  - `render_tile(..., fiber: int = 0, fibermode: Literal["axes","learned"]="axes", bg_power=None)` reads a 64 px margin when `fiber > 0`.
  - Volume tile route accepts `fiber`, `fibermode`; `learned` takes the background spectrum from interline patches of the Task 3 line model near the tile (falls back to `axes` with header `X-Fiber-Mode: axes` if there is no line model).
- [ ] **Step 1: Failing tests**:
  - `test_axes_filter_removes_grid_keeps_diagonal`: synthetic grid of horizontal+vertical stripes plus one 45° stroke → stripe energy drops ≥ 80 %, stroke contrast drops ≤ 25 %.
  - `test_no_seams_between_tiles`: filtered tiles (0,0) and (0,1) joined equal the centre of a 768 px single render within 2 grey levels.
  - `test_fiber_zero_is_identity`.
  - `test_learned_gain_suppresses_background_band`.
- [ ] **Step 2: Run** — Expected: FAIL.
- [ ] **Step 3: Implement**; panel Contrast gets "Fibre filter" switch, strength 0–100, mode select.
- [ ] **Step 4: Run** suites + build — Expected: PASS.
- [ ] **Step 5: Commit** `"fibre filter: FFT suppression of the fibre grid, axes or learned from interline background"`.

### Task 5: Scan comparison and blink

**Files:**
- Modify: `src/scrollkit/volume.py`, `src/scrollkit/server/{app,state}.py`, `web/src/{viewer,panel,main}.ts`
- Test: `tests/test_volume.py`, `tests/test_server.py`

**Interfaces:**
- Produces:
  - `volume.layer_stats(vol, layer) -> tuple[float, float]` (mean, std of non-zero voxels at the coarsest level ≥ 64 px), memoised per (volume, layer) in `AppState`.
  - `volume.diff_tile(a, b, level, ty, tx, layer, stats_a, stats_b, gain=40) -> uint8` = clip(128 + gain·(za − zb)); pixels zero in either scan → 0.
  - Volume tile route: `mode=diff&other=<volume>`; 422 if shapes differ, 404 if unknown.
  - Segment JSON: per volume `"comparable": [names of other volumes with identical shape]`.
  - Frontend: projection option "difference vs other scan" (only when comparable), key **B** toggles a second loaded volume layer between opacity 0 and 1.
- [ ] **Step 1: Failing tests**: `test_diff_of_identical_scans_is_flat_128`, `test_diff_uses_global_stats_not_per_tile` (brightness ramp across two tiles stays continuous), `test_diff_outside_segment_is_black`, server `test_diff_requires_same_shape`.
- [ ] **Step 2: Run** — Expected: FAIL.
- [ ] **Step 3: Implement**.
- [ ] **Step 4: Run** suites + build — Expected: PASS.
- [ ] **Step 5: Commit** `"scan comparison: normalised difference of two scans and instant blink"`.

### Task 6: Deep view and mirror

**Files:**
- Create: `src/scrollkit/deep.py`
- Modify: `src/scrollkit/server/{app,state}.py`, `src/scrollkit/catalog.py` (mesh ↔ volume id), `web/src/{viewer,panel,main,brush,aids}.ts`
- Test: `tests/test_deep.py`, `tests/test_online.py`, `web/src/aidsmath.test.ts`

**Interfaces:**
- Consumes: `catalog.load_tifxyz`, `dicom.open_scroll_volume`, `Catalog.list_volumes`.
- Produces:
  - `catalog.mesh_for(info: SegmentInfo, volume_name) -> str | None` and `catalog.scroll_volume_for(scroll, volume_name) -> VolumeInfo | None` (match on the 14-digit volume id; skip `.vcd3d`).
  - `deep.SurfaceMesh(tifxyz, out_shape)` with `points(level, ty, tx) -> (xyz float32[256,256,3], valid bool[256,256])` and `normals(...)` (unit, cross product of grid gradients, bilinear in the 1/20 grid; `-1`/NaN → invalid).
  - `deep.sample(levels, xyz, valid, level) -> uint8[256,256]` nearest voxel at scroll level `level`, reading only the touched bounding box; outside → 0.
  - `deep.SIGN` fixed by the online test.
  - Route `GET /api/tiles/deep/{s}/{g}/{v}/{level}/{ty}/{tx}.webp?offset=` (−60…60), 409 with reason when no mesh/scroll volume.
  - Segment JSON per volume `"deep": true|false` and `"deep_reason"`.
  - Frontend: Depth section "Read from 3D scan" switch + offset slider; **M** mirror via `viewer.viewport.setFlip`; brush/aids map screen↔image through the flip.
- [ ] **Step 1: Failing tests**:
  - `test_points_on_flat_mesh` (plane z = 100, offset 0 → z 100; offset 5 → z 105 · SIGN);
  - `test_invalid_mesh_points_render_black`; `test_sample_outside_volume_is_zero`;
  - `test_mesh_for_matches_volume_id`;
  - online `test_online_deep_offset_matches_surface_layers`: PHerc0172 demo segment, a 256 px tile at level 2, offsets −4, 0, +4 correlate best (r > 0.6) with surface layers 12, 16, 20 (decides `SIGN`);
  - vitest `flipX` maps image x ↔ width − x.
- [ ] **Step 2: Run** — Expected: FAIL.
- [ ] **Step 3: Implement** backend, set `SIGN` from the online test, then frontend.
- [ ] **Step 4: Run** suites (+ `-m online` for deep) + build — Expected: PASS.
- [ ] **Step 5: Commit** `"deep view through the 3D scroll volume and mirrored reading"`.

### Task 7: Docs, browser check, review

- [ ] README: one table row per new control/key and a short "What these views are" note (computed views, not ground truth).
- [ ] Browser check on PHerc0172 demo segment with a test server on port 8766 (`--labels-dir .superpowers/devlabels`, scratchpad cache): agreement/dispute visible; Detect text lines draws continuous lines; strongest hits removes interline noise; fibre filter removes the grid without seams; diff and B blink; deep offset ±10 and M mirror; painting while mirrored lands correctly. No console errors.
- [ ] Final whole-branch review on the most capable model; fix Critical/Important with RED→GREEN tests.
- [ ] Commit `"docs: reading methods"`.
