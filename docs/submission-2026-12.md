# Progress Prize submission — December 2026: scrollkit

**Repository:** https://github.com/REPLACE_ME/scrollkit (MIT)
**Category:** tooling / ink labeling

## What it is

scrollkit is a browser tool for viewing segments and labeling ink. It streams surface volumes directly from the open-data bucket, so you never download a whole segment. It also overlays the ink predictions that are already published for each segment and exports labels in the official `ink-labels` layout.

## The problem it addresses

The 2026 open-problems list says that full local copies of the data shut contributors out, and that many tools cannot stream. Labeling ink usually means downloading gigabytes per segment first. scrollkit opens any Zarr-backed segment within seconds and keeps local disk use under a hard limit, 10 GB by default. It runs on a laptop, a VM or free Colab.

## What's new

1. **Streaming with a hard disk limit.** Chunk-level reads from S3 go through an LRU disk cache, and empty (sparse) chunks are remembered as well. Tested on PHerc0172.
2. **Published predictions as an editable starting point.** The TIFFs in `ink-detection/` are converted once into a local multiscale pyramid and drawn over the segment, aligned even when their resolution differs from the volume. Labeling becomes correcting the model.
3. **Two-class labels: ink and confirmed not-ink.** Export writes `inklabels.zarr`, plus `supervision.zarr` marking the area that was actually labeled. The format matches the official PHerc1667 labels (OME-Zarr 0.5, zarr v3, uint8 0/255, levels 0–5); an automated test checks this against the bucket. Export reads in strips, so a 41600×79600 segment exports without loading it into RAM.
4. **Depth tools for spotting crackle.** Layer slider, max/mean projection over ±r layers, contrast window.

## How to try it

`pip install git+https://github.com/REPLACE_ME/scrollkit && scrollkit serve`, or open the Colab notebook in `notebooks/`.

## Demo

- Screenshot / GIF: TODO (record on PHerc0172 `20250917143559-w062_20250917143559205_flatboi`).
- Example exported labels: TODO (attach the exported `ink-labels/…` folder).

## Roadmap (next monthly submissions)

- January: project 2D labels into 3D CT space through the segment mesh (tifxyz), plus a depth probe. This turns every brush stroke into 3D training data.
- February: active-learning ink training in Colab, with a cross-scroll generalization report.
- March: a "first letters" finder that flags 4 cm² regions likely to contain 10+ letters.
