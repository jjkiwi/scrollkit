# February Colab Training Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Fine-tune the published PHerc0172 TimeSformer on the user's scrollkit labels in Colab, write a new ink map, uncertain places and a held-out score to a shared Drive folder, and show them in scrollkit.

**Architecture:** scrollkit (laptop) mirrors its label chunks into `<drive>/labels` with a hash manifest and reads finished run folders from `<drive>/runs`. A new subpackage `scrollkit.train` (torch, Colab only) snapshots the mirrored labels, fine-tunes, predicts, ranks uncertain places and scores a resampled PHerc1667 segment, writing one run folder per training. The notebook calls one function per run.

**Tech Stack:** Python 3.12, numpy, zarr 3, tifffile, FastAPI (existing); torch + timesformer-pytorch (new optional extra `train`); TypeScript panel (existing vite build into `src/scrollkit/static`).

**Spec:** `docs/superpowers/specs/2026-12-21-february-colab-training-design.md`

## Global Constraints

- Base weights: HF repo `scrollprize/timesformer_scroll5_july_retreat`, file `timesformer_scroll5_july_retreat_20241113070770_frepoch=9.ckpt`; fallback repo `scrollprize/timesformer_scroll5_27112024`.
- Model: `TimeSformer(dim=512, image_size=64, patch_size=16, num_frames=26, num_classes=16, channels=1, depth=8, heads=6, dim_head=64)`, output 4×4 logits per 64×64 patch.
- Input: 26 layers centred on the surface, `start = (N - 26) // 2` (33 layers → 3..28); uint16 `>> 8`; clip 0..200; divide by 255.
- Loss: 0.5·Dice + 0.5·BCE with label smoothing 0.25, masked to labelled cells; AdamW.
- Every run starts from the base weights; runs never overwrite each other; `run.json` holds settings, base repo/file, manifest hash, timings and `status` (`running` | `done` | `failed`).
- Drive layout: `<drive>/labels/<scroll>/<segment>/<volume>/labels.zarr/...`, `<drive>/labels-manifest.json` (written last), `<drive>/runs/<run id>/...`, `<drive>/runs/latest.txt`, run id `NNNN-YYYYMMDD-HHMM`.
- Mirror period 30 s; copies via temp file + rename; Colab waits up to 120 s for a hash-mismatched chunk, then skips and records it.
- Training time budget default 30 min; prediction stride default 32 (16 optional); Hann-weighted blending; valid (non-zero) surface only.
- Uncertain places: p in 0.35..0.65, inside text-line bands, top 20, spacing ≥ 2 mm, skip places already densely labelled.
- Held-out: one pinned PHerc1667 segment, resampled to ~7.91 µm (pyramid level nearest 7.91 µm in-plane; depth 109 @ 2.4 µm → 33 @ 7.91 µm around the middle layer); metrics F0.5 @ 0.5 and PR-AUC; base score cached on Drive.
- `drive_dir` unset ⇒ scrollkit behaves exactly as today (no mirror, Model panel hidden).
- The laptop never opens `checkpoint.ckpt`; `prediction.tif` is converted into the scrollkit cache (inside the cache cap).
- No torch import anywhere outside `scrollkit.train`; laptop tests needing torch use `pytest.importorskip("torch")`.
- Line endings LF for .py/.ts (run `sed -i 's/\r$//'` on edited files). Panel copy is English like the existing panel; notebook headings may be Polish.

## Review Focus

1. A stroke painted while the mirror copies (torn chunk on Drive) — Colab must never train on a chunk whose hash differs from the manifest; it waits, then skips and records. Test in Task 5.
2. A run folder still being written or left `running` by a dropped Colab session — scrollkit must not list it; the next run marks it `failed`. Tests in Tasks 3 and 9.
3. Labels on a segment whose surface volume has a depth other than 33 (e.g. 65) — layer window must recentre, not crash. Test in Task 5.
4. A segment with labels only of one class (all ink or all not-ink) — training must still run (balanced sampler degrades gracefully) and say so in `run.json`. Test in Task 6.
5. Drive folder missing or offline (G: not mounted) while scrollkit runs — mirror reports an error in the status line and retries; painting is unaffected. Test in Task 2.

---

### Task 1: Drive settings and layout helpers

**Files:**
- Create: `src/scrollkit/drive.py`
- Modify: `src/scrollkit/config.py`, `src/scrollkit/cli.py`, `start.bat`
- Test: `tests/test_drive.py`, `tests/test_config.py`, `tests/test_cli.py`

**Interfaces:**
- Produces: `Settings.drive_dir: Path | None` (env `SCROLLKIT_DRIVE_DIR`, CLI `--drive-dir`); in `drive.py`: `labels_mirror_dir(drive: Path) -> Path` (= drive/"labels"), `manifest_path(drive) -> Path` (= drive/"labels-manifest.json"), `runs_dir(drive) -> Path` (= drive/"runs"), `RUN_ID_RE = r"^\d{4}-\d{8}-\d{4}$"`, `next_run_id(runs: Path, now: datetime) -> str`.

- [ ] **Step 1: Write the failing tests**

```python
def test_drive_dir_from_env(monkeypatch, tmp_path):
    monkeypatch.setenv("SCROLLKIT_DRIVE_DIR", str(tmp_path))
    assert Settings.default().drive_dir == tmp_path

def test_drive_dir_default_none(monkeypatch):
    monkeypatch.delenv("SCROLLKIT_DRIVE_DIR", raising=False)
    assert Settings.default().drive_dir is None

def test_cli_drive_dir(tmp_path):
    s = build_settings(parse_args(["serve", "--drive-dir", str(tmp_path)]))
    assert s.drive_dir == tmp_path

def test_next_run_id_counts_up(tmp_path):
    (tmp_path / "0001-20270104-1530").mkdir(); (tmp_path / "junk").mkdir()
    assert next_run_id(tmp_path, datetime(2027, 1, 5, 9, 7)) == "0002-20270105-0907"
    assert next_run_id(tmp_path / "missing", datetime(2027, 1, 5, 9, 7)) == "0001-20270105-0907"
```

- [ ] **Step 2: Run and see them fail** — `.venv/Scripts/python -m pytest tests/test_drive.py tests/test_config.py tests/test_cli.py -q` → FAIL (`drive_dir` / `scrollkit.drive` missing).
- [ ] **Step 3: Implement** the field, env, CLI flag (printed in the startup line when set), and `drive.py` helpers. `start.bat` gets a commented line `rem set SCROLLKIT_DRIVE_DIR=G:\My Drive\scrollkit`.
- [ ] **Step 4: Run** the same command → PASS; full `pytest -q` → all pass.
- [ ] **Step 5: Commit** `git commit -m "drive: settings and Drive folder layout"`.

### Task 2: Label mirror to Drive

**Files:**
- Create: `src/scrollkit/mirror.py`
- Modify: `src/scrollkit/server/app.py` (start/stop mirror thread in lifespan when `drive_dir` set; `GET /api/drive/status`)
- Test: `tests/test_mirror.py`, `tests/test_server.py`

**Interfaces:**
- Consumes: Task 1 helpers.
- Produces: `class LabelMirror(labels_dir: Path, drive_dir: Path)` with `sync_once() -> SyncResult` (`copied: int, unchanged: int, error: str | None, at: float`), `start(period: float = 30.0)`, `stop()`, `status() -> dict` (`{"enabled", "last_sync", "copied", "error"}`). Manifest JSON: `{"version": 1, "written": iso, "chunks": {"<scroll>/<segment>/<volume>/labels.zarr/<rel>": "<sha256>"}, "meta": {"<scroll>/<segment>/<volume>": <meta.json content>}}`. `GET /api/drive/status` returns `status()` or `{"enabled": false}`.

- [ ] **Step 1: Write the failing tests**
  - `test_sync_copies_new_and_changed_chunks_only`: paint via `LabelStore.apply_stroke`, `sync_once()` → `copied > 0`; second `sync_once()` → `copied == 0`; another stroke → only the touched chunk files copied.
  - `test_manifest_written_last_and_matches_files`: after sync every manifest hash equals sha256 of the mirrored file; manifest mtime ≥ every chunk mtime.
  - `test_copy_is_atomic`: monkeypatch `os.replace` to record calls; every write lands via `<name>.tmp-*` then `os.replace`; no `.tmp-` files left after sync.
  - `test_drive_missing_reports_error_and_recovers`: `drive_dir` pointing to a non-existent drive path whose parent is missing → `error` set, no exception; create it → next sync `error is None`.
  - `test_status_endpoint_disabled_without_drive` and `test_status_endpoint_reports_sync` (server with `drive_dir=tmp`).
- [ ] **Step 2: Run** `pytest tests/test_mirror.py tests/test_server.py -q` → FAIL (module missing).
- [ ] **Step 3: Implement** `LabelMirror`: walk `labels_dir`, compare (size, mtime_ns) against an in-memory index then sha256 only changed files, copy changed files atomically, write manifest last (also atomically). Thread loop catches every exception into `error`. Never deletes anything on Drive.
- [ ] **Step 4: Run** → PASS; full suite → PASS.
- [ ] **Step 5: Commit** `git commit -m "mirror: copy label chunks to Drive with a hash manifest"`.

### Task 3: Read run folders and serve them

**Files:**
- Create: `src/scrollkit/runs.py`
- Modify: `src/scrollkit/catalog.py` (`PredictionInfo.local: Path | None = None`), `src/scrollkit/predictions.py` (local copy instead of `fs.get` when `local`), `src/scrollkit/server/state.py` (append `mine-<run id>` predictions), `src/scrollkit/server/app.py` (`GET /api/runs/{scroll}/{segment}/{volume}`)
- Test: `tests/test_runs.py`, `tests/test_predictions.py`, `tests/test_server.py`

**Interfaces:**
- Consumes: Task 1 `runs_dir`.
- Produces: `@dataclass RunInfo(id, created, status, settings: dict, heldout: dict | None, base_heldout: dict | None, val: dict | None, labels_used: dict)`; `list_runs(drive: Path) -> list[RunInfo]` (only `status == "done"`, newest first, malformed `run.json` skipped); `run_prediction(drive, run_id, scroll, segment, volume) -> Path | None`; `run_uncertain(drive, run_id, scroll, segment, volume) -> list[dict]`. API returns `{"runs": [{"id", "created", "labels_used", "val", "heldout", "base_heldout", "has_prediction", "uncertain": [...]}]}`; `[]` when `drive_dir` unset. Prediction name `mine-<run id>`, `volume_hint` = volume.
- `heldout.json` shape (written by Task 8): `{"segment": str, "base": {"f05": float, "prauc": float}, "run": {"f05": float, "prauc": float}}`.

- [ ] **Step 1: Write the failing tests**
  - `test_list_runs_skips_running_failed_and_malformed` (four fixture folders, one valid).
  - `test_run_prediction_path_and_missing`.
  - `test_local_prediction_overlay_converts_without_fs` (tiny tif in tmp, `PredictionInfo(..., local=path)`, `fs=None`, tile values match).
  - `test_segment_lists_mine_predictions_for_matching_volume_only` (server, drive_dir fixture with run for volume A; describe for volume B lacks it).
  - `test_runs_endpoint_empty_without_drive`, `test_runs_endpoint_lists_scores_and_uncertain`.
- [ ] **Step 2: Run** `pytest tests/test_runs.py tests/test_predictions.py tests/test_server.py -q` → FAIL.
- [ ] **Step 3: Implement.** Cache key for mine predictions includes the run id so a new run never reuses an old conversion. The run list is re-read at most every 60 s (time-based cache in state).
- [ ] **Step 4: Run** → PASS; full suite → PASS.
- [ ] **Step 5: Commit** `git commit -m "runs: list finished Colab runs and show their ink maps"`.

### Task 4: Model panel

**Files:**
- Create: `web/src/model.ts`, `web/src/model.test.ts`
- Modify: `web/src/panel.ts`, `web/src/main.ts`, `web/src/api.ts`, `src/scrollkit/static/*` (build)
- Test: `web/src/model.test.ts`

**Interfaces:**
- Consumes: `GET /api/runs/...`, `GET /api/drive/status` (Tasks 2–3); existing pin jump (`gotoPlace` logic used by the Places list).
- Produces: `formatScore(base: {f05:number}|null, run: {f05:number}|null): string` → e.g. `"base 0.41 → 0.44 ▲"`, `"base 0.41 → 0.38 ▼"`, `"—"`; `syncText(status, now: number): string` → `"labels synced 12 s ago"`, `"Drive error: <msg>"`, `"Drive not set (see README)"`. Panel section `<h3>Model</h3>` after "Ink prediction": sync line, runs list (click selects run and its `mine-` overlay), "Where to label" list (click jumps x, y, layer). Section hidden when status `enabled: false` except the hint line.

- [ ] **Step 1: Write the failing tests** for `formatScore` (up, down, missing) and `syncText` (seconds, minutes, error, disabled).
- [ ] **Step 2: Run** `cd web && npx vitest run` → FAIL.
- [ ] **Step 3: Implement** helpers and panel wiring; refresh both endpoints on panel open and every 60 s.
- [ ] **Step 4: Run** `npx vitest run` → PASS; `npm run build` → no errors; Python suite PASS.
- [ ] **Step 5: Commit** `git commit -m "panel: Model section with runs, scores and where to label"`.

### Task 5: Training data — snapshot and patches

**Files:**
- Create: `src/scrollkit/train/__init__.py`, `src/scrollkit/train/snapshot.py`, `src/scrollkit/train/patches.py`
- Modify: `pyproject.toml` (extra `train = ["torch>=2.2", "timesformer-pytorch>=0.4", "huggingface_hub>=0.23"]`)
- Test: `tests/test_train_snapshot.py`, `tests/test_train_patches.py` (numpy only, no torch)

**Interfaces:**
- Consumes: manifest format (Task 2).
- Produces:
  - `snapshot_labels(drive: Path, dest: Path, wait_s: float = 120, poll_s: float = 5) -> Snapshot` with `Snapshot(stores: list[tuple[str, str, str]], manifest_sha: str, skipped: list[str])`; `dest` gets the same tree as `<drive>/labels`.
  - `layer_window(depth: int, n: int = 26) -> tuple[int, int]` (start, end exclusive); raises `ValueError` when `depth < n`.
  - `normalize(x: np.ndarray) -> np.ndarray` float32 per Global Constraints.
  - `PatchIndex.build(ink: np.ndarray, notink: np.ndarray, valid: np.ndarray, size: int = 64, val_fraction: float = 0.1, seed: int = 0)` with `.train`, `.val` (arrays of (y, x) top-left), `.classes` (`{"ink": n, "notink": n}`); val split by connected components of the labelled area.
  - `targets(ink_patch, notink_patch) -> tuple[np.ndarray, np.ndarray]`: 4×4 target (ink fraction of labelled pixels per 16×16 cell) and 4×4 weight (1 where ≥ 50 % labelled, else 0).

- [ ] **Step 1: Write the failing tests**
  - `test_snapshot_copies_only_manifest_matching_chunks` (a chunk whose bytes differ from the manifest hash and never fixes itself → in `skipped`, absent from dest; `wait_s=0.2`, `poll_s=0.05`).
  - `test_snapshot_waits_for_lagging_chunk` (chunk fixed by a timer thread after 0.1 s → copied, not skipped).
  - `test_layer_window`: `layer_window(33) == (3, 29)`, `layer_window(65) == (19, 45)`, `layer_window(26) == (0, 26)`, `layer_window(20)` raises.
  - `test_normalize_uint16_and_clip`: uint16 51200 → 200/255; uint8 250 → 200/255; uint8 100 → 100/255.
  - `test_targets_masking`: half-labelled cell → weight 1 with fraction; 25 %-labelled cell → weight 0.
  - `test_val_split_by_component`: two separate strokes → each wholly in train or wholly in val.
- [ ] **Step 2: Run** `pytest tests/test_train_snapshot.py tests/test_train_patches.py -q` → FAIL.
- [ ] **Step 3: Implement.** `scrollkit.train.__init__` must not import torch.
- [ ] **Step 4: Run** → PASS; full suite → PASS.
- [ ] **Step 5: Commit** `git commit -m "train: label snapshot from Drive and patch sampling"`.

### Task 6: Model loading and fine-tuning loop

**Files:**
- Create: `src/scrollkit/train/model.py`, `src/scrollkit/train/loop.py`
- Test: `tests/test_train_loop.py` (`pytest.importorskip("torch")`, `pytest.importorskip("timesformer_pytorch")`); install the extra into `.venv` with the CPU torch wheel.

**Interfaces:**
- Consumes: Task 5 `PatchIndex`, `targets`, `normalize`, `layer_window`.
- Produces:
  - `build_model(tiny: bool = False) -> torch.nn.Module` (forward: `(B, 26, 64, 64)` float → `(B, 1, 4, 4)` logits; `tiny` uses dim 32, depth 1, heads 2 for tests).
  - `load_base(path: Path, tiny: bool = False) -> torch.nn.Module`: reads a Lightning checkpoint (`state_dict` keys prefixed `backbone.`), strict on backbone keys.
  - `masked_loss(logits, target, weight) -> torch.Tensor` (0.5 Dice + 0.5 smoothed BCE over weighted cells only).
  - `fine_tune(model, reader, index: PatchIndex, budget_s: float, lr: float, epochs: int, batch: int, device) -> TrainReport` with `TrainReport(epochs_done, stopped_by_budget: bool, val_f1: float | None, val_loss: float | None, one_class: bool, history: list[dict])`; `reader(y, x) -> (layers ndarray (26,64,64), ink (64,64), notink (64,64))`.

- [ ] **Step 1: Write the failing tests**
  - `test_load_base_roundtrip` (save tiny model's state_dict with `backbone.` prefix inside `{"state_dict": ...}`, load, outputs equal).
  - `test_masked_loss_ignores_unweighted_cells` (changing logits where weight 0 does not change loss).
  - `test_fine_tune_learns_synthetic_ink` (tiny model, synthetic bright-stroke data, 40 steps CPU: val F1 rises above 0.8).
  - `test_fine_tune_stops_on_budget` (`budget_s=0.01` → `stopped_by_budget` and `epochs_done <= 1`).
  - `test_fine_tune_one_class_runs_and_flags` (only ink labels → completes, `one_class True`).
- [ ] **Step 2: Run** `pytest tests/test_train_loop.py -q` → FAIL (module missing; not skipped — torch installed).
- [ ] **Step 3: Implement.** Balanced sampling between ink and not-ink patches when both exist; augmentations flips, 90° rotations, brightness/contrast jitter, layer shift ±2 (shift by re-reading a window offset by k, clamped to the volume). Defaults recorded in `TrainReport`/`run.json`: lr 1e-5, epochs 10, batch 64.
- [ ] **Step 4: Run** → PASS; full suite → PASS.
- [ ] **Step 5: Commit** `git commit -m "train: load the base TimeSformer and fine-tune on masked labels"`.

### Task 7: Prediction and uncertain places

**Files:**
- Create: `src/scrollkit/train/predict.py`, `src/scrollkit/train/uncertain.py`
- Test: `tests/test_train_predict.py` (torch-gated), `tests/test_train_uncertain.py` (numpy only)

**Interfaces:**
- Consumes: Task 6 model; `scrollkit.textlines.find_lines`, `band_masks`.
- Produces:
  - `predict_map(model, read_window, shape: tuple[int, int], valid: np.ndarray, stride: int = 32, batch: int = 256, device="cpu", progress=None) -> np.ndarray` uint8 (H, W); `read_window(y, x) -> (26, 64, 64)`; `valid` at full resolution or at 1/8 (nearest-upsampled).
  - `write_prediction_tif(path: Path, pred: np.ndarray)` (tiled, deflate, readable by `predictions._convert`).
  - `uncertain_places(pred: np.ndarray, ink: np.ndarray, notink: np.ndarray, voxel_um: float, mid_layer: int, n: int = 20, spacing_mm: float = 2.0) -> list[dict]` → `[{"x", "y", "layer", "p", "why"}]`.

- [ ] **Step 1: Write the failing tests**
  - `test_predict_map_blends_without_seams` (constant-output fake model → constant map inside valid, 0 outside valid).
  - `test_predict_map_edges_covered` (shape not a multiple of stride → no unpredicted valid border).
  - `test_written_tif_converts` (`write_prediction_tif` then `predictions._convert` → level 0 equals input).
  - `test_uncertain_picks_mid_probability_in_lines_and_spaces_them` (synthetic map with line bands and p=128 blobs; outside-line blobs ignored; pairwise distance ≥ 2 mm / voxel_um px; ≤ 20 results).
  - `test_uncertain_skips_densely_labelled` (blob fully covered by ink labels is not returned).
- [ ] **Step 2: Run** → FAIL.
- [ ] **Step 3: Implement.** Hann window weights per 64×64 tile; work in row strips to keep memory under ~2 GB for 12600×13740.
- [ ] **Step 4: Run** → PASS; full suite → PASS.
- [ ] **Step 5: Commit** `git commit -m "train: sliding-window ink map and uncertain places"`.

### Task 8: Held-out check on PHerc1667

**Files:**
- Create: `src/scrollkit/train/heldout.py`
- Test: `tests/test_train_heldout.py` (numpy only), `tests/test_online.py` (online: resampled shapes of the pinned segment)

**Interfaces:**
- Consumes: Task 7 `predict_map`.
- Produces:
  - `HELDOUT = {"scroll": "PHerc1667", "segment": <pinned>, "volume": <2.399um volume name>, "labels": <ink-labels path>}` — the builder picks the segment by the spec's rule (smallest labelled area that still has text) and records why in a code comment.
  - `resample_depth(stack: np.ndarray, src_um: float, dst_um: float, n_out: int = 33) -> np.ndarray` (linear interpolation along depth around the middle layer).
  - `pick_level(level_um: list[float], target_um: float = 7.91) -> int`.
  - `scores(pred: np.ndarray, ink: np.ndarray, supervised: np.ndarray) -> dict` → `{"f05": float, "prauc": float}`.
  - `run_heldout(model, drive: Path, device, cache_base: bool = True) -> dict` (heldout.json shape from Task 3; base result cached at `<drive>/runs/heldout-base.json`, keyed by base repo/file).

- [ ] **Step 1: Write the failing tests**
  - `test_resample_depth_109_to_33_keeps_middle_peak` (Gaussian peak at layer 54 → peak at output layer 16).
  - `test_pick_level` (`[2.4, 4.8, 9.6, 19.2]` → 2).
  - `test_scores_perfect_and_random` (perfect → f05 1, prauc 1; constant map → prauc ≈ positive rate).
  - `test_scores_ignore_unsupervised_pixels`.
  - Online `test_online_heldout_segment_resamples` (reads only metadata + one chunk; checks pinned paths exist and the bounding-box read size is ≤ 2 GB).
- [ ] **Step 2: Run** → FAIL.
- [ ] **Step 3: Implement**; reading the supervised bounding box only; raise a clear error if it would exceed 2 GB.
- [ ] **Step 4: Run** offline suite → PASS; `pytest -m online tests/test_online.py -k heldout -q` → PASS.
- [ ] **Step 5: Commit** `git commit -m "train: held-out score on resampled PHerc1667"`.

### Task 9: Run orchestration and Colab notebook

**Files:**
- Create: `src/scrollkit/train/run.py`
- Modify: `notebooks/scrollkit_colab.ipynb` (second part "Uczenie"), `src/scrollkit/colab.py` (`launch` accepts `drive_dir`), `README.md` (Drive for desktop setup in stream mode, `--drive-dir`, training round walkthrough)
- Test: `tests/test_train_run.py` (torch-gated, tiny model, fake readers)

**Interfaces:**
- Consumes: Tasks 1, 5–8.
- Produces: `train_round(drive: Path, segments: list[tuple[str, str, str]] | None = None, budget_min: float = 30, stride: int = 32, use_interline_notink: bool = False, base: str = "july_retreat", device: str | None = None, _tiny: bool = False, _readers=None) -> str` (returns run id). Stages in order, each recorded in `run.json["stages"]`: `snapshot`, `train`, `predict`, `uncertain`, `heldout`, then `status: "done"` and `runs/latest.txt`. Before starting, any run left `running` is set to `failed`. `resume(drive, run_id)` re-runs only stages not marked finished.

- [ ] **Step 1: Write the failing tests**
  - `test_train_round_writes_complete_run_folder` (tiny model, fake readers: `run.json` done, prediction.tif per labelled store, uncertain.json, heldout.json, latest.txt; `list_runs` from Task 3 lists it).
  - `test_stale_running_run_marked_failed`.
  - `test_resume_skips_finished_stages` (monkeypatch train to raise after snapshot; resume does not repeat snapshot).
  - `test_interline_notink_off_by_default_and_recorded`.
- [ ] **Step 2: Run** → FAIL.
- [ ] **Step 3: Implement** `train_round`; with `use_interline_notink` on, the interline bands from `textlines.band_masks` (line model of the published maps' mean) are added as not-ink where the user left no label; base weights via `huggingface_hub.hf_hub_download` into `/content/hf` (or a temp dir), never into the Drive folder. Notebook cells: install `.[train]` plus `pytorch-lightning` (needed only to unpickle the checkpoint), mount Drive, list labelled segments, `train_round(...)` with a time-estimate print, final summary line.
- [ ] **Step 4: Run** → PASS; full Python suite and vitest → PASS.
- [ ] **Step 5: Commit** `git commit -m "train: one-call training round and Colab notebook part"`.

## Final checks (after Task 9)

- Online suite: `.venv/Scripts/python -m pytest -m online -q` → all pass.
- Browser check on a test server (port 8766, `--drive-dir` pointing at a scratch folder holding a fixture run): Model section shows the run with its score, `mine-<id>` overlay draws, a "Where to label" click jumps, sync line updates after a stroke.
- One real GPU run is the user's step in Colab; the final message says so plainly.
