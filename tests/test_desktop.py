from gooslicer import desktop


def test_launcher_and_icon(tmp_path, monkeypatch):
    monkeypatch.setenv("XDG_DATA_HOME", str(tmp_path))
    text = desktop.launcher_text("/usr/bin/gooslicer")
    assert "Exec=/usr/bin/gooslicer gui %F" in text and "model/stl;" in text
    done = desktop.install(set_defaults=False)
    assert desktop.launcher_path().is_file() and desktop.icon_path().is_file()
    assert len(done) == 2
    icon = desktop.make_icon(64)
    assert icon.shape == (64, 64, 4) and icon[0, 0, 3] == 0 and icon[32, 32, 3] == 255
    desktop.remove()
    assert not desktop.launcher_path().exists() and not desktop.icon_path().exists()
