# Progress Prize submission, December 2026: scrollkit

> **DRAFT, not submitted.** Form: December 2026 Progress Prizes. Deadline: December 31, 2026, 11:59pm Pacific.

## Form fields

| Field | Answer |
|---|---|
| Full name | *(fill in)* |
| Team | Individual *(confirm)* |
| Discord display name | *(optional)* |
| URL | https://github.com/jjkiwi/scrollkit |

## What is your contribution?

**scrollkit** (MIT) is a browser tool for finding, checking and labeling ink on any Zarr-backed segment, streamed from the open-data
bucket. It can also turn a mesh and the 3D scan into ink maps on an ordinary laptop: it renders the surface, runs three community ink models
on the CPU and averages them. A Colab notebook does the model part on a GPU.

![One place on PHerc0172 w081 in scrollkit: scan, published map, reader-v4, mean of three](img/scrollkit-w081.gif)

### Why we built it

- **To look at the scans ourselves.** We wanted to browse a scroll by hand, mark a place that looks like ink, and use those marks to teach a
  model.
- **To do it on an ordinary laptop.** Full scans are far too big for one. We set ourselves a limit of about 10 GB on disk, so scrollkit streams
  only the part on screen.
- **To make the scrolls easy to show to others.** We think it could also be useful in teaching: a university seminar, or a high-school history
  lesson about Herculaneum. Students can move through a real scan, switch the ink map on and off, and see how hidden writing is
  searched for. There are no scan files to download beforehand and no special graphics card is needed, so a teacher's work laptop should be
  enough. It needs a one-time installation (Python 3.11 or newer) and an internet connection. We have not tried it in a classroom yet.

### 1. Which scroll data did you work on?

- PHerc0172 (Scroll 5): segments w062 and w081, 7.91 um surface volumes, the 3D scan, the tifxyz mesh and the published ink maps.
- PHerc0841 (three segments) and PHerc0009B (one segment): published ink maps and official ink labels, for the comparison below.
- PHerc0358: the public mesh X5c by The Greek Library Team and the 3D scan, to test `scrollkit ink` on text that is already confirmed.
- PHerc1667: official labels, to check our export format.

### 2. How does it increase the probability of reading the scrolls?

It shortens the path from "a segment is published" to "a person checks a possible letter against the scan":

- **No local copy.** Only the chunks on screen are downloaded, under a disk limit you set. We work on a laptop with 16 GB of RAM and no
  NVIDIA GPU.
- **Better maps without training.** The notebook runs reader-v4, reader-v3 (both by DomRusso2) and argus-v3 (by ruiconte) through the
  organizers' inference code. It stops unless each model reproduces its own published map first.
- **From a mesh to an ink map without a GPU.** `scrollkit ink` renders the 31 layers around a tifxyz mesh straight from the 3D scan, reading
  only the chunks it needs, and runs the models on the CPU. People who trace new surfaces can test them the same evening.
- **Checking tools next to the map.** Blink between two scans, depth probe, reading up to 60 voxels beyond the layers through the 3D scan,
  mirror view, agreement and dispute between models, text-line detection, letter outlines at real size, pins with notes.
- **Corrections become data.** Ink and not-ink strokes export in the official `ink-labels` layout, and also as 3D voxel labels in the
  scroll's own grid.

### 3. What does it enable that was not possible before?

- Going from a mesh to an averaged three-model ink map with one command on a laptop without an NVIDIA GPU. An interrupted run continues
  where it stopped.
- Going from a published segment to a side-by-side check and exportable labels, with a browser only.
- Turning 2D strokes into 3D labels in the scan's voxel grid, through the segment's mesh, from the same interface.

We do not claim a new ink model. The models are other people's work and are credited above.

### 4. What evidence have you provided?

**Averaging three models, on four segments with official labels.** None of the four segments is in the published training configuration of
reader-v3, and the authors describe the other two as built on the same data. Three are from PHerc0841, a scroll the models never trained on. The fourth is
from PHerc0009B, where other segments of the same scroll were used for training.

| Map | AUC | Average precision | False ink at 80% recall |
|---|---|---|---|
| ink_9um (organizers' baseline) | 0.755 | 0.570 | 49.0% |
| reader-v4 | 0.875 | 0.751 | 22.3% |
| reader-v3 | 0.888 | 0.776 | 19.2% |
| argus-v3 | 0.893 | 0.780 | **16.2%** |
| **mean of the last three** | **0.896** | **0.791** | 16.3% |

![Official labels, baseline, two single models and the mean on four segments](img/submission-2026-12/four-segments.jpg)

*Each window is the 1200 px square with the most labeled area, chosen without looking at any prediction. Gray = not labeled.*

The mean has the best or equal average precision on all four segments, but its lead over argus-v3 is small and it does not lower false ink.

**`scrollkit ink` against the published data.** One 1520 x 1520 px window of PHerc0009B (about 1.7 cm2), on an Intel i5 laptop with 16 GB of
RAM:

| Compared with the published file | Correlation |
|---|---|
| rendered surface, each of the 31 layers | at least 0.99999 |
| reader-v4 map | 0.990 |
| argus-v3 map | 0.986 |
| reader-v3 map | 0.978 |

Rendering and three models, each in both reading directions, took about 12 minutes while the laptop was also doing other work.

**Known text on a scroll the models never trained on: PHerc0358.** The Greek Library Team (Jules Deret, Thibault Wagret, Luc Pommeret) won the
First Letters Prize for this scroll and [published their mesh](https://github.com/l-pommeret/PHerc0358-first-letters). We gave that mesh and
the public 3D scan to `scrollkit ink` on the laptop. The same four lines appear, and they disappear when the layers are read in reverse order:

![The team's published map, scrollkit's reader-v4 and three-model mean, and the reverse-order control](img/submission-2026-12/pherc0358-x5c.jpg)

| scrollkit map, compared with the team's published Reader V3 image | Correlation | Layers in reverse order |
|---|---|---|
| reader-v3 | 0.954 | 0.149 |
| argus-v3 | 0.881 | 0.084 |
| reader-v4 | 0.843 | 0.137 |
| mean of the three | 0.951 | 0.146 |

The window is 30.7 x 24.9 mm. Both sides use the tone range of the published image (0.20 to 0.70). The team averaged four passes and we ran one,
so an exact match is not expected. The run took about 55 minutes on battery, including about 8 minutes when the laptop was asleep. The
discovery, the surface and the reading are the team's work; this only tests our tool.

**A segment none of the models trained on: PHerc0172 w081.** In Colab all three models reproduced their published PHerc0009B map (agreement
1.000). On w081 reader-v4 draws thin, separate strokes where the published map has blots; the mean is thicker but has a cleaner background:

![Row 7 of the right column of w081 on three maps](img/submission-2026-12/w081-row7.jpg)

We see KAI KAK here, and the older map, from a different network, shows the same shapes. This is a working observation by a
non-papyrologist, made with AI help. It has not been confirmed by a papyrologist and is not claimed as a new reading.

**Software.** 337 offline Python tests and 43 frontend tests, plus online tests that compare our export with the official PHerc1667 labels in the bucket.

### Known limits

- `scrollkit ink` was tested on one Windows laptop, not on Linux or macOS and not on a clean computer.
- The PHerc0358 test shows that the tool works on a good surface. It does not make surfaces, and a poor mesh gives a poor map.
- Four segments from two scrolls are few, so a difference of 0.01 may be chance. Only PHerc0841 is a fully unseen scroll.
- The origin of the PHerc0841 and PHerc0009B labels is an open question (ScrollPrize/villa issue 3057). If models helped make them, our
  scores may be too optimistic.
- The three models share one architecture and much of their training data, so their agreement is not independent confirmation.
- PHerc0172 w062 was in their training data. We do not use it as evidence.
- Fine-tuning in Colab from painted labels is included, but has only been tested on synthetic data so far. No results are claimed.
- Things we tried that did not work well enough: matching letters by template (5 of 13 known letters on PHerc0009B) and a crack-texture
  filter (kept 17% of ink and 13% of background in its best layer there).

## How to try it

```bash
pip install git+https://github.com/jjkiwi/scrollkit
scrollkit serve
```

Ink maps on your own computer: `scrollkit ink`, with an example in the README.

Ink maps in Colab: `notebooks/reader_v4_colab.ipynb` (GPU runtime). Unzip the result into `~/.scrollkit/maps` and the maps appear in the
viewer.

## Credits

Models: DomRusso2 (reader-v3, reader-v4), ruiconte (argus-v3), Vesuvius Challenge (ink_9um, published maps, labels, inference code).
PHerc0358 mesh and reference image: The Greek Library Team, CC BY-NC 4.0. Data: Vesuvius Challenge, CC BY-NC 4.0. scrollkit was written with substantial help from Claude (Anthropic).
