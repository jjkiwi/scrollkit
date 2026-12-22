import numpy as np
import tifffile

from scrollkit.maps import local_maps, map_filename

SEG = "20250917143559-w062_20250917143559205_flatboi"
VOL = "7.91um-53keV-volume-20241024131838"


def put(root, name):
    p = root / name
    p.parent.mkdir(parents=True, exist_ok=True)
    tifffile.imwrite(p, np.zeros((4, 4), np.uint8))
    return p


def test_maps_are_found_by_file_name_also_in_an_unzipped_folder(tmp_path):
    p = put(tmp_path / "reader-v4-wyniki", map_filename("reader-v4", "PHerc0172", SEG, VOL))
    found = local_maps(tmp_path, "PHerc0172", SEG)
    assert [(m.name, m.volume_hint, m.local) for m in found] == [("mine-reader-v4", VOL, p)]


def test_browser_copy_suffix_is_ignored_and_listed_once(tmp_path):
    n = map_filename("reader-v4", "PHerc0172", SEG, VOL)
    put(tmp_path, n)
    put(tmp_path, n.replace(".tif", " (1).tif"))
    assert [m.volume_hint for m in local_maps(tmp_path, "PHerc0172", SEG)] == [VOL]


def test_other_segments_and_stray_files_are_ignored(tmp_path):
    put(tmp_path, map_filename("reader-v4", "PHerc0172", "other", VOL))
    put(tmp_path, "holiday.tif")
    assert local_maps(tmp_path, "PHerc0172", SEG) == []
    assert local_maps(tmp_path / "missing", "PHerc0172", SEG) == []
    assert local_maps(None, "PHerc0172", SEG) == []
