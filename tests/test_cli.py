from scrollkit.cli import build_settings, parse_args


def test_cli_defaults(monkeypatch):
    monkeypatch.delenv("SCROLLKIT_CACHE_GB", raising=False)
    a = parse_args(["serve"])
    assert (a.host, a.port, a.open_browser) == ("127.0.0.1", 8765, True)
    assert build_settings(a).cache_limit_bytes == 10 * 1024**3


def test_cli_overrides(tmp_path):
    a = parse_args(["serve", "--cache-gb", "2", "--cache-dir", str(tmp_path / "c"),
                    "--labels-dir", str(tmp_path / "l"), "--no-open-browser", "--host", "0.0.0.0"])
    s = build_settings(a)
    assert s.cache_limit_bytes == 2 * 1024**3
    assert s.cache_dir == tmp_path / "c" and s.labels_dir == tmp_path / "l"
    assert a.open_browser is False and a.host == "0.0.0.0"
