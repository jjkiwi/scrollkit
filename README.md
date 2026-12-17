# scrollkit

**Browse any Vesuvius Challenge segment straight from the open-data bucket, see the published ink predictions on top of it, and paint ink / not-ink labels. Labels export in the official `ink-labels` format. You never download a whole segment.**

The 2026 open-problems list names two pain points: full local copies of the data shut contributors out, and many tools cannot stream. scrollkit is built around both:

- **Streaming first.** Surface volumes are OME-Zarr in `s3://vesuvius-challenge-open-data`. scrollkit reads only the chunks under your viewport. A disk cache with LRU eviction keeps local data under a limit you set (10 GB by default). The current usage shows in the top bar.
- **Correct the model, don't start from scratch.** The ink-detection TIFFs already published next to each segment are drawn as an overlay, with opacity and threshold controls. Labelling then means confirming or rejecting what the model sees.
- **Labels in the official layout.** Export writes `<segment>/ink-labels/<res>um-volume-<id>/<YYYYMMDD>/{inklabels,supervision}.zarr`: OME-Zarr 0.5, zarr v3, uint8 values 0/255, levels 0–5. This matches the files the organizers publish. It also writes Grand Prize 2023 style PNGs (`inklabels.png`, `mask.png`, `notink.png`) for segments up to 400 Mpx.
- **Runs anywhere.** One `pip install` works locally, on a rented VM or in Google Colab, and needs no Node.js.

## Install & run

```bash
pip install git+https://github.com/REPLACE_ME/scrollkit
scrollkit serve            # opens http://127.0.0.1:8765
```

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
| Export | Official zarr or PNG. The saved path is shown in the panel. |

Labels are saved after every stroke to `<labels-dir>/<scroll>/<segment>/<volume>/`. The selected segment, layer and view are kept in the URL, so a reload brings you back to the same spot.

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
