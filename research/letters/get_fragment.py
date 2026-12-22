"""Fetch the fragment around the pin (both scans, four ink maps) into DATA/all.npz. Usage: get_fragment.py DATA"""
import glob, os, sys, time
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import zarr

D = sys.argv[1]
Y0, Y1, X0, X1 = 5248, 6400, 3456, 6272
B = ("https://vesuvius-challenge-open-data.s3.us-east-1.amazonaws.com/PHerc0172/segments/"
     "20250917143559-w062_20250917143559205_flatboi/surface-volumes/7.91um-53keV-volume-")


def scan(name):
    a = zarr.open_group(B + name + ".zarr", mode="r")["0"]
    out = np.zeros((33, Y1 - Y0, X1 - X0), np.uint8)

    def strip(y):
        for k in range(6):
            try:
                out[:, y - Y0:y - Y0 + 128] = a[:, y:y + 128, X0:X1]
                return
            except Exception:
                if k == 5:
                    raise
                time.sleep(1 + k)
    with ThreadPoolExecutor(4) as p:
        list(p.map(strip, range(Y0, Y1, 128)))
    return out


z = {}
# the ink maps come from the viewer's cache: open the segment and its predictions in scrollkit first
for p in sorted(glob.glob(os.path.expanduser("~/.scrollkit/cache/predictions/PHerc0172-20250917143559-*.zarr"))):
    k = ("a" if "20241024131838" in p else "b") + ("_july" if "july" in p else "_nov")
    z[k] = np.asarray(zarr.open_group(p, mode="r")["0"][Y0:Y1, X0:X1])
assert len(z) == 4, f"need 4 cached ink maps, found {sorted(z)}"
z["v2024"], z["v2026"] = scan("20241024131838"), scan("20261206143101")
os.makedirs(D, exist_ok=True)
np.savez(f"{D}/all.npz", **z)
print({k: v.shape for k, v in z.items()})
