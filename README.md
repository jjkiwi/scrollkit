# scrollkit

**Browse any Vesuvius Challenge segment straight from the open-data bucket, see the published ink predictions on top of it, and paint ink / not-ink labels. Labels export in the official `ink-labels` format. You never download a whole segment.**

The 2026 open-problems list names two pain points: full local copies of the data shut contributors out, and many tools cannot stream. scrollkit is built around both:

- **Streaming first.** Surface volumes are OME-Zarr in `s3://vesuvius-challenge-open-data`. scrollkit reads only the chunks under your viewport. A disk cache with LRU eviction keeps local data under a limit you set (10 GB by default). The current usage shows in the top bar.
- **Correct the model, don't start from scratch.** The ink-detection TIFFs already published next to each segment are drawn as an overlay, with opacity and threshold controls. Labelling then means confirming or rejecting what the model sees.
- **Labels in the official layout.** Export writes `<segment>/ink-labels/<res>um-volume-<id>/<YYYYMMDD>/{inklabels,supervision}.zarr`: OME-Zarr 0.5, zarr v3, uint8 values 0/255, levels 0–5. This matches the files the organizers publish. It also writes Grand Prize 2023 style PNGs (`inklabels.png`, `mask.png`, `notink.png`) for segments up to 400 Mpx.
- **Runs anywhere.** One `pip install` works locally, on a rented VM or in Google Colab, and needs no Node.js.

## Install & run

```bash
pip install git+https://github.com/jjkiwi/scrollkit
scrollkit serve            # opens http://127.0.0.1:8765
```

On Windows, from a clone of this repo, double-click `start.bat` (cache limit 20 GB; edit the file to change it): the first run creates `.venv` and installs scrollkit, later runs just start it. If it is already running, the browser opens on it.

Options: `--cache-gb 10`, `--cache-dir`, `--labels-dir`, `--host 0.0.0.0` (on a VM; tunnel or firewall it yourself), `--port`.
The same settings can come from the environment variables `SCROLLKIT_CACHE_GB`, `SCROLLKIT_CACHE_DIR` and `SCROLLKIT_LABELS_DIR`.

**Colab:** open `notebooks/scrollkit_colab.ipynb` and run both cells. Labels go to `MyDrive/scrollkit-labels`, so they survive runtime restarts.

## Using it

| Control | What it does |
|---|---|
| Scroll / Segment / Volume | Pick any segment that has a Zarr surface volume (most current segments do). |
| Layer, `[` `]` | Depth inside the surface volume. |
| Projection | Single layer, or max/mean over ±r layers. Max makes crackle easier to see. |
| Contrast | Low/high window. |
| Ink prediction, `P` | Overlay of a published prediction. The one that belongs to the selected volume is preselected. |
| `1` Ink · `2` Not ink · `E` Erase · `V` Pan | Brush tools. Space+drag pans while a brush is active. |
| Ctrl+Z | Undo (50 strokes). |
| `G` Letter | A Greek letter outline at real size follows the cursor (height 0.5–5 mm, default 2.5 mm), with cap and base lines to compare a whole row. Click pins it with a note. |
| `L` Line | Drag along a row of text to draw a guide line. "Repeat last line" copies it at the set spacing (default 4.6 mm) to show where the other rows should be. |
| `K` Place pin | Remembers a place: position plus the current layer, with a note. Click an entry under "Places" to go back to it on that layer. |
| Shift+click | Deletes the nearest template, line or pin. |
| Export | Official zarr or PNG. The saved path is shown in the panel. |
| Ink prediction: "All models: agreement" / "dispute" | Agreement is stronger where more of the published models see ink (default when there are two or more). Dispute marks in magenta where they disagree: good places to check by hand. |
| Detect text lines, "Lines: strongest hits" | Finds the rows of text from the predictions (once per segment, then cached) and keeps only the strongest hits inside the rows. The "top %" slider sets how strong; the threshold is the local background measured between rows. Optional: export the space between rows as not-ink (your own ink strokes always win). |
| `F` fibre filter | Suppresses the horizontal/vertical papyrus fibre stripes. Diagonals and curves stay. "Learned" removes what the space between text rows looks like (needs detected lines, otherwise falls back). |
| Projection "difference vs other scan", `B` | When a segment has another scan on the same grid (e.g. 2024 and 2026), shows their normalised difference; `B` swaps instantly between the two scans. |
| Read from 3D scan, offset | Reads the scroll's 3D scan along the segment surface, ±60 voxels (±0.5 mm), beyond the 33 layers, so you can look at the neighbouring wrap. Offset k looks like layer 16 + k. |
| `M` mirror | Mirrors the view left-right, to read ink that was offset (mirror-imaged) onto the neighbouring wrap. Brush and aids follow the mirror. |

Labels are saved after every stroke to `<labels-dir>/<scroll>/<segment>/<volume>/`. Reading aids (templates, lines, place pins) go to `annotations.json` in the same folder; they are never part of the exported labels. A scale bar in the corner shows real millimetres. The selected segment, layer and view are kept in the URL, so a reload brings you back to the same spot.

## Open the CT scan in a DICOM viewer

`scrollkit export-dicom` cuts a box out of a scroll's 3D CT volume and writes it as a DICOM CT series
(one `.dcm` file per slice), ready for RadiAnt, Horos/OsiriX, 3D Slicer or any PACS viewer.
It reads straight from S3; only the box is downloaded.

```
scrollkit volumes PHerc0172
scrollkit export-dicom PHerc0172 --size 512 --out dicom-crop
scrollkit export-dicom PHerc0172 --level 3 --size 64,838,1138 --out dicom-whole-section
```

- `--center z,y,x` in full-resolution voxels (default: the middle of the volume); `--size N` or `z,y,x` voxels at `--level`.
- `--level` 0 is full resolution; each level halves it (level 3 shows a whole cross-section of the scroll).
- A box is limited to 1024³ voxels (about 2 GB of files); use a higher `--level` for bigger areas.
- Pixel spacing and slice positions are real millimetres (7.91 µm = 0.00791 mm), so the viewer's ruler is correct.
- Values are raw scan intensities, not Hounsfield units: the CT window presets (bone, lung) do not apply. A window is set from the data.

## Cut out the clean weave

`scrollkit clean-weave SCROLL --segment SEGMENT [--volume SCAN] [--name "Claude is my friend"] [--keep 0.25]`
(needs `pip install -e ".[weave]"`) reads a segment scan from S3 and writes a copy to `~/.scrollkit/volumes/`
in which clean papyrus weave and air are white. What stays, with its original scan values, are places dense in
thin dark lines that run *across* the fibres, as cracked ink does. The copy appears in the **Volume** list.

- Projection *max* / *mean* looks through the white, so a large `r` shows what is left of all layers at once.
- **B** blinks between the cleaned copy and the original scan.
- Labels, pins and guide lines made on the copy belong to the original scan (same pixels).
- An interrupted run continues where it stopped when you start it again.

It finds suspicious texture, not ink. On two test areas of PHerc0172, kept places fell on the published ink maps
about twice as often as on empty papyrus in layers 18-22, and barely more often in layers 10-14.

## Train your own ink model in Colab (February stage)

Labels you paint on the laptop are copied to a Google Drive folder; Colab fine-tunes the published
PHerc0172 model (`scrollprize/timesformer_scroll5_july_retreat`, MIT) on them and writes the results back.

1. Install **Google Drive for desktop** and sign in. Keep its default *stream files* mode, so the 456 MB
   model checkpoints in `runs/` stay online and never fill your disk.
2. Create the folder `My Drive\scrollkit` and start scrollkit with it, e.g. remove `rem` from the
   `SCROLLKIT_DRIVE_DIR` line in `start.bat`, or run
   `scrollkit serve --drive-dir "G:\My Drive\scrollkit"`.
   The **Model** panel section then shows "labels synced N s ago" (every 30 s; painting stays local and fast).
3. Open `notebooks/scrollkit_colab.ipynb` in Colab with a GPU and run the "Uczenie" part.
4. Back in scrollkit, pick the run in **Model**: its map `mine-<run>` appears in the prediction list,
   "Where to label" lists ~20 places where the model is unsure (click to jump there), and the run shows its
   score on a PHerc1667 segment it never saw next to the base model's (`base 0.41 → 0.44 ▲`). A falling
   score means the model is learning your strokes rather than ink.

Every round starts from the base weights with all labels so far and gets its own folder
`runs/NNNN-YYYYMMDD-HHMM/` (`run.json`, `checkpoint.ckpt`, per-scan `prediction.tif` and `uncertain.json`,
`heldout.json`). Nothing is overwritten.

## Running community ink models in Colab

`notebooks/reader_v4_colab.ipynb` runs reader-v4, reader-v3 (DomRusso2) and argus-v3 (ruiconte), all MIT, through the
organizers' inference command and averages their maps. On four segments with official ink labels that none of them
trained on (PHerc0841 x3, PHerc0009B x1) the average precision was 0.792 for the mean, 0.780 for argus-v3, 0.776 for
reader-v3 and 0.751 for reader-v4. Four segments are few: the lead over argus-v3 is small.

The notebook first reproduces each model's published map on PHerc0009B as a control, then reads PHerc0172 w081 (not in
the training data) and w062 (a training segment, so not independent evidence). Unzip the result into
`~/.scrollkit/maps`; the maps appear in the prediction list as `mine-combined`, `mine-reader-v4` and so on. Any map
named `<name>__<scroll>__<segment>__<volume>.tif` in that folder is listed the same way.

## Limits (December release)

- Only segments with a Zarr surface volume. Older TIFF-stack segments are not supported yet, because they cannot be read in pieces.
- Labels belong to one (segment, surface volume) pair, in that volume's pixel grid.
- Next releases: projecting labels into 3D (CT space) with a depth probe, training an ink model in Colab with active learning, and a "first letters" finder.

## Development

```bash
pip install -e ".[dev]"
pytest                 # offline tests
pytest -m online       # tests against the real bucket (PHerc0172 demo, PHerc1667 official labels)
cd web && npm install && npm run build   # rebuilds src/scrollkit/static
```

Data: Vesuvius Challenge open data, CC-BY-NC 4.0. Code: MIT.
