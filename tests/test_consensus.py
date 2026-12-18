import numpy as np

from scrollkit.consensus import agreement_rgba, dispute_rgba, mean_map


def _stack():
    s = np.zeros((3, 4, 4), np.uint8)
    s[:, 0, 0] = 200            # A: 3/3 votes
    s[0, 0, 1] = 200            # B: 1/3
    s[0:2, 0, 3] = 200          # D: 2/3
    return s                    # C = (0, 2): 0/3


def test_agreement_alpha_grows_with_votes():
    a = agreement_rgba(_stack(), 128)[..., 3]
    assert a[0, 0] > a[0, 1] > 0 and a[0, 2] == 0


def test_dispute_marks_only_split_pixels():
    a = dispute_rgba(_stack(), 128)[..., 3]
    assert a[0, 0] == 0 and a[0, 2] == 0
    assert a[0, 1] > 0 and a[0, 3] > 0


def test_mean_map_is_rounded_mean():
    s = np.stack([np.full((2, 2), v, np.uint8) for v in (10, 20, 31)])
    assert (mean_map(s) == 20).all()
