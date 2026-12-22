# Letter matching on one PHerc0172 line

Scripts behind the attempt to read the line around the pin at x 3874, y 5810 (layer 19). Run from the repo root
with `.venv/Scripts/python` (needs `pip install -e ".[dev,train]"`):

1. `research/letters/get_fragment.py research/letters/data` fetches both scans and the cached ink maps.
2. `research/letters/view.py research/letters/data` renders the layers with ink outlines.
3. `research/letters/get_masks.py research/letters/masks research/letters/data` fetches 14 Herculaneum ink masks.
4. `research/letters/match.py research/letters/data` matches hand-drawn letter shapes.
5. `research/letters/match_real.py research/letters/data research/letters/masks` adds the real letters.

**Result (2026-12-22): no letter can be read.** On damaged real letters the drawn templates were right 15% of the time
while claiming 37%. With real templates the two scans named the same letter for 2 of 8 signs (25%), against 23% for
blobs that are not letters.

`masks/` and `data/` are git-ignored. The masks come from
[scrollprize/profilometer](https://huggingface.co/datasets/scrollprize/profilometer), CC BY-NC 4.0: do not commit them.
