import pytest

from scrollkit.colab import launch


def test_launch_outside_colab_raises():
    with pytest.raises(RuntimeError, match="Not running in Google Colab"):
        launch(mount_drive=False)


def test_launch_accepts_drive_dir_and_still_refuses_outside_colab():
    with pytest.raises(RuntimeError, match="Not running in Google Colab"):
        launch(mount_drive=False, drive_dir="/content/drive/MyDrive/scrollkit")
