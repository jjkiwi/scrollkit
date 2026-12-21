import numpy as np

from scrollkit.train.uncertain import uncertain_places

UM = 7.91


def _scene():
    h, w = 1600, 2400
    pred = np.full((h, w), 20, np.uint8)
    band8 = np.zeros((h // 8, w // 8), bool)
    band8[20:40, :] = True                      # one text line, level-0 rows 160..320
    band8[120:140, :] = True                    # another, rows 960..1120
    for cx in range(100, 2300, 200):            # unsure blobs inside the first line
        pred[220:260, cx:cx + 40] = 128
    pred[1000:1040, 300:340] = 128              # one in the second line
    pred[600:640, 600:640] = 128                # unsure but between lines: ignored
    pred[1000:1040, 1500:1540] = 250            # sure ink in a line: ignored
    return pred, band8


def test_uncertain_picks_mid_probability_in_lines_and_spaces_them():
    pred, band8 = _scene()
    z = np.zeros_like(pred)
    pts = uncertain_places(pred, z, z, UM, mid_layer=16, n=20, spacing_mm=2.0, band=band8)
    assert 1 <= len(pts) <= 20
    min_px = 2.0 * 1000 / UM
    for a in pts:
        assert set(a) == {"x", "y", "layer", "p", "why"}
        assert a["layer"] == 16 and 0.35 <= a["p"] <= 0.65
        assert 160 <= a["y"] <= 320 or 960 <= a["y"] <= 1120        # inside a line
        for b in pts:
            if a is not b:
                assert np.hypot(a["x"] - b["x"], a["y"] - b["y"]) >= min_px
    assert any(960 <= a["y"] <= 1120 for a in pts)


def test_uncertain_skips_densely_labelled():
    pred, band8 = _scene()
    ink = np.zeros_like(pred)
    ink[990:1050, 290:350] = 255                 # the user already labelled the second-line blob
    pts = uncertain_places(pred, ink, np.zeros_like(pred), UM, mid_layer=16, band=band8)
    assert not any(960 <= a["y"] <= 1120 for a in pts)


def test_uncertain_without_lines_falls_back_to_whole_surface():
    rng = np.random.default_rng(0)
    pred = rng.integers(0, 60, (800, 800)).astype(np.uint8)
    pred[300:340, 300:340] = 128
    z = np.zeros_like(pred)
    pts = uncertain_places(pred, z, z, UM, mid_layer=16)
    assert pts and abs(pts[0]["x"] - 320) < 40 and abs(pts[0]["y"] - 320) < 40
