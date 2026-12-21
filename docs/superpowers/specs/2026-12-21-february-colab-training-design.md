# February stage: fine-tuning an ink model in Colab on the user's corrections

Status: draft for approval (2026-12-21). Builds on the December viewer
(`2026-12-17-scroll-ink-viewer-design.md`), the reading methods
(`2026-12-18-reading-methods-design.md`) and the January stage
(`2026-12-19-january-3d-labels-depth-probe-design.md`).

## Intent and why

The user paints ink / not-ink in scrollkit on PHerc0172. The published ink
maps show text *lines* but not readable *letters*. The February stage turns
the user's strokes into a sharper model: fine-tune the organizers' existing
PHerc0172 model on the user's corrections in Google Colab Pro, bring the new
ink map back into scrollkit as an overlay, let the model point at the places
where a correction would teach it most, and check after every training that
it still finds ink on a scroll it never saw. Target: a monthly Progress
Prize submission, and a step towards First Letters.

## Decisions taken with the user

- **Start from an existing model and fine-tune it (option A).** Not from
  scratch, not a tiny model of our own.
- **Labels and results travel through a shared Google Drive folder.**
  scrollkit on the laptop writes labels into a Drive folder synchronised by
  Google Drive for desktop; Colab mounts the same Drive, reads labels from
  it and writes results back; scrollkit picks the results up by itself.
- Earlier, still binding: laptop downloads stay small (20 GB cache cap set
  in `start.bat`); Colab Pro does the GPU work; demo scroll PHerc0172,
  tests on PHerc1667; MIT licence for our code.

## Facts this design rests on (checked 2026-12-21)

- **Base model:** Hugging Face `scrollprize/timesformer_scroll5_july_retreat`,
  MIT licence, one checkpoint `timesformer_scroll5_july_retreat_20241113070770_frepoch=9.ckpt`
  (456 MB), "trained with papyrologists annotated labels during July text
  retreat". It is the newest *published* PHerc0172 model and produced the
  `july_retreat` map in S3. The newer `november19` map's weights are not
  published. The older `timesformer_scroll5_27112024` (pretrained on
  PHercParis4, fine-tuned on four 2024 PHerc0172 segments) stays a fallback.
- **Resolution:** the PHerc0172 volumes are 7.91 µm with 33 layers. The six
  labelled PHerc1667 segments are labelled only on a `2.399um` volume
  (109 layers × 41600 × 79600); PHerc0009B's one labelled segment is 2.401 µm.
- **Architecture** (villa `ink-detection/optimized_inference/model_timesformer.py`):
  `timesformer_pytorch.TimeSformer(dim=512, image_size=64, patch_size=16,
  num_frames=26, num_classes=16, channels=1, depth=8, heads=6, dim_head=64)`;
  input 26 layers × 64×64 px, output 4×4 logits upsampled ×16. Lightning
  checkpoint (`RegressionPLModel`).
- **Input normalisation** (villa `inference.py`): uint16 → `>>8` (our
  PHerc0172 volumes are already uint8); clip to
  0..200; divide by 255. Layer window centred on the surface: for N layers
  and W=26, `start=(N-W)//2`. For our 33-layer volumes: layers 3..28.
- **Original training recipe** (villa `deprecated/ink-detection/train_timesformer_og.py`):
  loss 0.5·Dice + 0.5·SoftBCE(smooth 0.25), AdamW, lr 3e-5 with warm-up,
  64 px patches, random layer-crop augmentation.
- **Official ink labels exist** for PHerc1667 (6 segments), PHercParis4 (8),
  PHerc0009B (1), none for PHerc0172. PHercParis4 is in the base model's
  pre-training, so it is no fair test; **PHerc1667 is the held-out scroll.**
- **Google Drive for desktop is not installed** on the user's laptop today
  (no install entry, no process). The user has to install it once.
- scrollkit today: labels live under `labels_dir` (`--labels-dir`,
  env `SCROLLKIT_LABELS_DIR`), one `LabelStore` per (scroll, segment,
  volume) with `ink_array()` / `notink_array()`; published predictions are
  converted to a local zarr pyramid by `predictions._convert_from(src, out)`
  and drawn by `PredictionOverlay`. The Colab notebook
  `notebooks/scrollkit_colab.ipynb` already mounts Drive.

## Goals

1. **Train:** one notebook cell ("Ucz") fine-tunes the base model on all
   labelled pixels of the chosen segment(s) and saves a new checkpoint to
   Drive. Ink strokes are positives, not-ink strokes negatives, unlabelled
   pixels are ignored by the loss.
2. **Predict:** the same run computes a new ink map for the segment and
   writes it to Drive. In scrollkit it appears in the "Ink prediction" list
   as `mine-<run>` next to the published maps; voting, blink and threshold
   work on it like on any other map.
3. **Where to label:** the run also writes a list of ~20 places where the
   new model is least sure (probability near 0.5, inside text lines, spread
   over the segment). scrollkit shows them as a list like "Places"; a click
   jumps there.
4. **Held-out check:** after every training the model predicts one fixed
   PHerc1667 segment with official labels and reports a score. scrollkit
   shows the score history per run, so a drop is visible at a glance.
5. **Runs are kept and comparable:** every training is a numbered run with
   its own folder (checkpoint, map, uncertain places, score, settings,
   label snapshot hash). Nothing is overwritten.

## Non-goals

- Training from scratch or on many scrolls at once (option B).
- Any training or inference on the laptop (Iris Xe, no CUDA).
- 3D ink detection models (the January 3D labels stay an export).
- Publishing models or labels anywhere public. Uploading to Hugging Face or
  S3 is out of scope; the user decides on publication later.
- Changing the model architecture.

## Anti-goals (failure even if it "works")

- A new map that looks sharper on PHerc0172 while the PHerc1667 score
  falls: that is overfitting to the user's strokes. The score must be shown
  next to every run, never hidden.
- Laptop downloads growing beyond the cache cap because of models or maps.
  The checkpoint never goes to the laptop; maps are downloaded as one
  compressed file per run.
- Losing or corrupting the user's labels through Drive sync. Colab only
  ever *reads* labels, and reads a consistent snapshot.
- Training silently on not-ink pixels from the automatic "between lines"
  bands unless the user ticked that option for the run.

## Constraints

- Colab Pro GPU (T4/L4/A100, whatever is assigned); sessions can drop, so a
  run must be resumable or cheap to restart, and every finished artefact is
  on Drive immediately.
- Drive for desktop syncs files, not transactions: a stroke can be
  half-synced while Colab reads. Colab must tolerate a torn read.
- scrollkit on Windows reads the Drive folder through the Drive for desktop
  virtual drive (usually `G:\My Drive\...`); the path is chosen by the user.
- Base model weights come from Hugging Face at run time in Colab; nothing is
  vendored into our repo.

## Approaches considered

| Approach | What it trades | Picked? |
|---|---|---|
| Shared Drive folder (Drive for desktop + Colab mount) | One install for the user; no manual file moves; sync lag of seconds to minutes | **Yes** (user's choice) |
| Everything in Colab, scrollkit through a tunnel | Nothing on the laptop; slow painting, sessions expire | No |
| Manual zip up/down | No install; several clicks every round | No |

Base model: `timesformer_scroll5` (the only published model fine-tuned on
PHerc0172). ResNet3D models were considered; they are not tuned on this
scroll and need wider layer windows, so they would start further from good.

## Calls made after the builder check (mine, for the user to check)

- **Base weights = `july_retreat`** (see Facts). "Base" in every comparison
  means this starting checkpoint.
- **Every run starts fresh from the base weights on all labels so far**, not
  from the previous run. Rounds cannot drift by stacking fine-tunes; a run
  is reproducible from its label snapshot.
- **Volume:** labels are per (segment, volume). A run trains on every
  labelled store of the chosen segment(s), both PHerc0172 volumes allowed
  (normalisation is checked per volume and recorded), and writes one
  `prediction.tif` per labelled (segment, volume).
- **Held-out at matched resolution:** PHerc1667 is brought to ~7.91 µm
  before predicting: the OME-Zarr pyramid level nearest 7.91 µm in-plane,
  then depth resampled from 109 layers at 2.4 µm to 33 layers at 7.91 µm
  around the middle layer; labels and supervision mask are resampled the
  same way. Only the supervised bounding box is read (size checked and
  capped). The score is shown as a trend ("still finds ink elsewhere"), not
  as an absolute quality number.
- **Labels stay on the laptop's disk; scrollkit mirrors them to Drive.**
  Painting keeps today's speed (no virtual-drive latency). A background job
  in scrollkit copies changed label chunks into `Drive/scrollkit/labels/`
  every 30 s via write-to-temp-then-rename, plus a `labels-manifest.json`
  written last (chunk list + hashes). Colab trusts only chunks matching the
  manifest, so a half-synced stroke is never read.
- **Checkpoints never sync to the laptop.** Drive for desktop is used in its
  default *stream* mode (files stay online until opened); scrollkit never
  opens `checkpoint.ckpt`; it reads `prediction.tif` once and converts it into
  its own cache (inside the 20 GB cap). The setup guide says to keep stream
  mode.

## Design

### Drive layout (one root folder, default `MyDrive/scrollkit/`)

```
scrollkit/
  labels/                  <- mirror of the laptop's labels, written by scrollkit; Colab reads it
  labels-manifest.json     <- written last by the mirror job
  runs/
    0001-20270104-1530/
      run.json             settings, base model, label snapshot hash, timings, status
      checkpoint.ckpt      fine-tuned weights (stays on Drive, never synced to the laptop's cache)
      <scroll>/<segment>/<volume>/
        prediction.tif     uint8 ink map, same pixel grid as the surface volume
        uncertain.json     [{x, y, layer, p, why}] about 20 places
      heldout.json         {scroll, segment, volume, metric values}
    latest -> run id written in runs/latest.txt (plain file, no symlink)
```

### Training (Colab, new module `scrollkit.train`, called from the notebook)

- **Snapshot first.** Copy the label chunks listed in `labels-manifest.json`
  into Colab's local disk, verify each hash, store the manifest hash in
  `run.json`. A chunk whose hash does not match yet (sync lag) is retried
  for up to 2 minutes, then skipped and recorded.
- **Patches:** 64×64 px windows centred on labelled pixels, 26 layers
  centred on the surface, normalised exactly as the base model expects.
  Every labelled pixel can be covered; positives and negatives are sampled
  in balance. Unlabelled pixels inside a patch are masked out of the loss
  (target 4×4 grid at 16 px; a cell counts when ≥ 50 % of its pixels are
  labelled, its target is the ink fraction of labelled pixels).
- **Hold back 10 % of strokes** (by stroke region, not by pixel) as an
  in-segment validation set; report its loss/F1 per epoch.
- **Recipe:** the base recipe (Dice+BCE, AdamW) with a lower lr suited to
  fine-tuning; augmentations: flips, 90° rotations, brightness/contrast
  jitter, layer-shift ±2. Exact values are the builder's, recorded in
  `run.json`.
- **Time budget:** the notebook shows an estimate before starting and
  stops at a user-set limit (default 30 minutes of training).
- Optional switch "use between-lines bands as not-ink" (off by default);
  reuses the reading-methods line model.

### Prediction and uncertainty (Colab)

- Sliding window like the official inference (tile 64, stride 32 by
  default to fit Colab time; stride 16 optional), only where the surface is
  valid (non-zero), Hann-weighted blending, written as `prediction.tif`.
- **Uncertain places:** from the new map, take pixels in text lines (line
  model) with p in 0.35..0.65, cluster them, rank clusters by size × closeness
  to 0.5, keep the top 20 with a minimum spacing of 2 mm, skip places
  already densely labelled. Each entry carries x, y, the surface's middle
  layer and a short reason.

### Held-out check (Colab)

- Fixed held-out segment: one PHerc1667 segment with official
  `inklabels.zarr` + `supervision.zarr`, chosen by the builder (smallest
  labelled area that still has text) and pinned by name in code; resampled
  to ~7.91 µm as described in "Calls made".
- Predict only the supervised area; report F0.5 at threshold 0.5 and the
  area under the precision-recall curve, for the base model once (cached on
  Drive) and for every run. `heldout.json` holds both, so the panel can show
  "base 0.41 → run 3 0.44".

### scrollkit (laptop)

- New setting `drive_dir` (`--drive-dir`, env `SCROLLKIT_DRIVE_DIR`), e.g.
  `G:\My Drive\scrollkit`. Unset: the mirror and the Model panel are off and
  everything works as today. `start.bat` gets a commented example.
- **Label mirror** as described in "Calls made"; status line in the panel
  ("labels synced 12 s ago" / error text).
- **Predictions list** gets entries `mine-<run id>` for every run folder
  that has `prediction.tif` for the open segment/volume. They load through
  the existing `PredictionOverlay` path (converted once into the cache).
  A run still being written (no `status: done` in `run.json`) is not listed.
- **New panel section "Model"**: list of runs (id, date, labels used,
  held-out score with the base score for comparison, in-segment F1), and a
  list "Where to label" from the selected run's `uncertain.json`; a click
  jumps there (same behaviour as place pins). New runs appear without
  restarting scrollkit (re-scan on panel open and every 60 s).
- No training controls in scrollkit: the "Ucz" button lives in the
  notebook. scrollkit only shows a hint how to start a run.

### Colab notebook

- Existing `scrollkit_colab.ipynb` gets a second part "Uczenie":
  install (`timesformer-pytorch`, `pytorch-lightning`, `segmentation-models-pytorch`),
  mount Drive, choose segment(s) from those that have labels, one "Ucz"
  cell (snapshot → train → predict → uncertain → held-out → mark done),
  progress bar and a final summary line.
- Restart-safe: a run interrupted before `done` is left as is and marked
  `failed` by the next run; finished stages are not redone when the user
  re-runs the same run id.

## Size

A project: 5 parts (Drive-aware settings, training module, prediction +
uncertainty, held-out check, scrollkit panel + notebook). Two to three
weeks of evenings; a first end-to-end run is the milestone for the
February Progress Prize.

## Left to the builder

- Exact learning rate, epochs, batch size, augmentation magnitudes (record
  them in `run.json`).
- Which PHerc1667 segment is the held-out one (rule above).
- How to unit-test GPU code on the laptop: tests run the training loop on
  CPU with a tiny TimeSformer config and synthetic data; one optional
  online test downloads the real checkpoint header only.
- Panel layout details, matching the existing panel style.
