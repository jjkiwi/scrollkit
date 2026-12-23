# scrollkit

**Browse any Vesuvius Challenge segment straight from the open-data bucket, see the published ink predictions on top of it, and paint ink / not-ink labels. Labels export in the official `ink-labels` format. You never download a whole segment.**

![One place on PHerc0172 w081: the scan alone, the published ink map, reader-v4, and the mean of three models](docs/img/scrollkit-w081.gif)

*The same papyrus with no overlay, the published ink map, reader-v4, and the mean of three community models. The maps show where models
suspect ink; the letters have not been confirmed by a papyrologist.*

The 2026 open-problems list names two pain points: full local copies of the data shut contributors out, and many tools cannot stream. scrollkit is built around both:

- **Streaming first.** Surface volumes are OME-Zarr in `s3://vesuvius-challenge-open-data`. scrollkit reads only the chunks under your viewport. A disk cache with LRU eviction keeps local data under a limit you set (10 GB by default). The current usage shows in the top bar.
- **Correct the model, don't start from scratch.** The ink-detection TIFFs already published next to each segment are drawn as an overlay, with opacity and threshold controls. Labelling then means confirming or rejecting what the model sees.
- **Labels in the official layout.** Export writes `<segment>/ink-labels/<res>um-volume-<id>/<YYYYMMDD>/{inklabels,supervision}.zarr`: OME-Zarr 0.5, zarr v3, uint8 values 0/255, levels 0–5. This matches the files the organizers publish. It also writes Grand Prize 2023 style PNGs (`inklabels.png`, `mask.png`, `notink.png`) for segments up to 400 Mpx.
- **Ink maps on a laptop.** `scrollkit ink` goes from a surface mesh and the scroll's 3D scan to the maps of three community ink models, with no GPU ([details](#ink-maps-on-your-own-computer)).
- **Runs anywhere.** One `pip install` works locally, on a rented VM or in Google Colab, and needs no Node.js.

## Install & run

```bash
pip install git+https://github.com/jjkiwi/scrollkit
scrollkit serve            # opens http://127.0.0.1:8765
```

On Windows, from a clone of this repo, double-click `start.bat` (cache limit 20 GB; edit the file to change it): the first run creates `.venv` and installs scrollkit, later runs just start it. If it is already running, the browser opens on it.

Options: `--cache-gb 10`, `--cache-dir`, `--labels-dir`, `--host 0.0.0.0` (on a VM; tunnel or firewall it yourself), `--port`.
The same settings can come from the environment variables `SCROLLKIT_CACHE_GB`, `SCROLLKIT_CACHE_DIR` and `SCROLLKIT_LABELS_DIR`.

**Colab:** open `notebooks/scrollkit_colab.ipynb` and run the first two code cells. Labels go to `MyDrive/scrollkit-labels`, so they survive runtime restarts.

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
| Export | Official zarr, PNG, or 3D labels: every painted pixel becomes a short column of voxels in the scroll's 3D scan. The saved path is shown in the panel. |
| `D` Depth probe | Click a point to plot its brightness through all layers and up to 60 voxels beyond them in the 3D scan. Click the plot to go to that depth. |
| Ink prediction: "All models: agreement" / "dispute" | Agreement is stronger where more of the published models see ink (default when there are two or more). Dispute marks in magenta where they disagree: good places to check by hand. |
| Detect text lines, "Lines: strongest hits" | Finds the rows of text from the predictions (once per segment, then cached) and keeps only the strongest hits inside the rows. The "top %" slider sets how strong; the threshold is the local background measured between rows. Optional: export the space between rows as not-ink (your own ink strokes always win). |
| `F` fibre filter | Suppresses the horizontal/vertical papyrus fibre stripes. Diagonals and curves stay. "Learned" removes what the space between text rows looks like (needs detected lines, otherwise falls back). |
| Projection "difference vs other scan", `B` | When a segment has another scan on the same grid (e.g. 2024 and 2026), shows their normalised difference; `B` swaps instantly between the two scans. |
| Read from 3D scan, offset | Reads the scroll's 3D scan along the segment surface, ±60 voxels (±0.5 mm), beyond the 33 layers, so you can look at the neighbouring wrap. Offset k looks like layer 16 + k. |
| `M` mirror | Mirrors the view left-right, to read ink that was offset (mirror-imaged) onto the neighbouring wrap. Brush and aids follow the mirror. |

Labels are saved after every stroke to `<labels-dir>/<scroll>/<segment>/<volume>/`. Reading aids (templates, lines, place pins) go to `annotations.json` in the same folder; they are never part of the exported labels. The same segment can be open in several tabs: each tab saves only what was added or deleted in it, so none overwrites another. A scale bar in the corner shows real millimetres. The selected segment, layer and view are kept in the URL, so a reload brings you back to the same spot.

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

## Train your own ink model in Colab

Experimental: so far this has been tested on synthetic data only, not in a full run on real labels.

Labels you paint on the laptop are copied to a Google Drive folder; Colab fine-tunes the published
PHerc0172 model (`scrollprize/timesformer_scroll5_july_retreat`, MIT) on them and writes the results back.

1. Install **Google Drive for desktop** and sign in. Keep its default *stream files* mode, so the 456 MB
   model checkpoints in `runs/` stay online and never fill your disk.
2. Create the folder `My Drive\scrollkit` and start scrollkit with it, e.g. remove `rem` from the
   `SCROLLKIT_DRIVE_DIR` line in `start.bat`, or run
   `scrollkit serve --drive-dir "G:\My Drive\scrollkit"`.
   The **Model** panel section then shows "labels synced N s ago" (every 30 s; painting stays local and fast).
3. Open `notebooks/scrollkit_colab.ipynb` in Colab with a GPU and run the "Train a model on your labels" part.
4. Back in scrollkit, pick the run in **Model**: its map `mine-<run>` appears in the prediction list,
   "Where to label" lists ~20 places where the model is unsure (click to jump there), and the run shows its
   score on a PHerc1667 segment it never saw next to the base model's (`base 0.41 → 0.44 ▲`). A falling
   score means the model is learning your strokes rather than ink.

Every round starts from the base weights with all labels so far and gets its own folder
`runs/NNNN-YYYYMMDD-HHMM/` (`run.json`, `checkpoint.ckpt`, per-scan `prediction.tif` and `uncertain.json`,
`heldout.json`). Nothing is overwritten.

## Running community ink models in Colab

`notebooks/reader_v4_colab.ipynb` runs reader-v4, reader-v3 (DomRusso2) and argus-v3 (ruiconte), all MIT, through the
organizers' inference command and averages their maps. Mean scores on four segments with official ink labels (PHerc0841 x3,
PHerc0009B x1). None of the four is in the published training configuration of reader-v3, which we checked; the authors
describe the other two models as built on the same data:

| Map | AUC | Average precision | False ink at 80% recall |
|---|---|---|---|
| ink_9um (organizers' baseline) | 0.755 | 0.570 | 49.0% |
| reader-v4 | 0.875 | 0.751 | 22.3% |
| reader-v3 | 0.888 | 0.776 | 19.2% |
| argus-v3 | 0.893 | 0.780 | 16.2% |
| mean of the last three | 0.896 | 0.791 | 16.3% |

![Official labels, baseline, two single models and the mean on four segments](docs/img/submission-2026-12/four-segments.jpg)

Read these with care. Four segments are few and the lead over argus-v3 is small. Other segments of PHerc0009B were used for training, so
only PHerc0841 is a fully unseen scroll. Whether models helped to make the official labels is
[an open question](https://github.com/ScrollPrize/villa/issues/3057).

The notebook first reproduces each model's published map on PHerc0009B as a control, then reads PHerc0172 w081 (not in
that configuration either) and w062 (a training segment, so not independent evidence). Unzip the result into
`~/.scrollkit/maps`; the maps appear in the prediction list as `mine-combined`, `mine-reader-v4` and so on. Any map
named `<name>__<scroll>__<segment>__<volume>.tif` in that folder is listed the same way.

## Ink maps on your own computer

`scrollkit ink` takes a surface mesh (tifxyz) and the scroll's 3D scan and makes ink maps, on an ordinary CPU. It also
works for a surface that has no published surface volume, such as your own mesh. An example with visible letters:

```
scrollkit volumes PHerc0009B
scrollkit ink --scroll PHerc0009B --mesh PHerc0009B/segments/20250919125754-auto_grown_20250919055754487_inp_hr/mesh/20250919125754-on-20250521125136-8.64um.tifxyz --volume 20250521125136-8.640um-1.2m-116keV-masked --window 2900,3260,1520,1520
```

It renders the 31 layers around the surface at full resolution, runs the models in both reading directions, averages
them, and prints the folder with the maps (`.tif`) and previews (`.png`). If you interrupt it, the same command
continues.

- `--mesh` is a path inside the open-data bucket or a folder on your computer. `--volume` must be the scan the mesh was made on.
- `--window y,x,height,width` reads only a part, in surface pixels (at least 256 x 256). Without it the whole surface is read.
- `--straighten` turns the surface so that its fibres run along the image axes, as in the published segments (needs
  `pip install -e ".[weave]"`). Turned maps do not fit the segment's pixels, so the viewer does not list them.
- `--models` takes any of `reader-v4,argus-v3,reader-v3` (default: all three). `--out` and `--work` choose the folders.
- When the mesh belongs to a published segment, the maps also appear in the viewer's prediction list as `mine-ink-...`.

Before you start:

- **Time.** The example (1.7 cm², three models) took 12 minutes on a 16 GB laptop with no graphics card, in use for other
  work at the same time: 3 for rendering, 3-4 for each model. That is about 7 minutes per cm², so hours for a whole segment.
  Rendering depends on your connection. Start with a window.
- **Disk.** About 0.5 GB for a surface of 4 cm², about 1 GB with `--straighten`, plus a few GB once for the
  models and their Python environment. The command checks the free space first.
- **Tools.** The first run needs `git` and `uv` (`pip install uv`), and downloads the models (0.55 GB) and their environment.
- **Scan.** The models know scans with voxels of about 8-9 µm. On finer scans expect poor maps.
- **Check.** In the example the rendered surface equals the published surface volume (99.5% of voxels exactly, the rest
  differ by 1). The maps correlate 0.99 (reader-v4, argus-v3) and 0.98 (reader-v3) with the published maps of the same
  place. They differ most within 128 pixels of the window's edge, so make the window larger than the part you need.
- **Meaning.** A map shows where a model suspects ink. It is not a reading, and models also mark things that are not
  ink. Compare the models and both directions, and look at the scan itself.

## Limits

- Only segments with a Zarr surface volume. Older TIFF-stack segments are not supported, because they cannot be read in pieces.
- Labels belong to one (segment, surface volume) pair, in that volume's pixel grid. Moving them between scans is not supported.
- 3D labels use our own simple layout (0 = unlabeled, 1 = not ink, 2 = ink), because there is no official one yet.
- Written and tested on Windows and in Colab. Linux and macOS should work but have not been tried by us.

## Development

```bash
pip install -e ".[dev]"
pytest                 # offline tests
pytest -m online       # tests against the real bucket (PHerc0172 demo, PHerc1667 official labels)
cd web && npm install && npm run build   # rebuilds src/scrollkit/static
```

Data: Vesuvius Challenge open data, CC-BY-NC 4.0. Code: MIT.
