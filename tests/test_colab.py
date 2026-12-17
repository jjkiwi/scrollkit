import pytest

from scrollkit.colab import launch


def test_launch_outside_colab_raises():
    with pytest.raises(RuntimeError, match="Not running in Google Colab"):
        launch(mount_drive=False)
