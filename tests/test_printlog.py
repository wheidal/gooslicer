import pytest
import trimesh

from gooslicer import printlog
from gooslicer.cli import main


@pytest.fixture
def goo_files(tmp_path, monkeypatch):
    monkeypatch.setenv("XDG_DATA_HOME", str(tmp_path / "data"))
    trimesh.creation.box([5, 5, 1]).export(tmp_path / "b.stl")
    files = []
    for e in (2.0, 2.4, 2.8):
        out = tmp_path / f"b{e}.goo"
        assert main(["slice", str(tmp_path / "b.stl"), "-o", str(out), "--no-checks",
                     "--set", f"exposure.normal_s={e}"]) == 0
        files.append(out)
    return files


def test_log_and_summary(goo_files, capsys):
    for f in goo_files:
        assert main(["log", "add", str(f)]) == 0
    e = printlog.read()
    assert [x.id for x in e] == [1, 2, 3] and e[1].exposure_s == 2.4 and e[0].layers > 0
    assert main(["log", "result", "1", "failed", "--temp", "18", "--note", "soft"]) == 0
    assert main(["log", "result", "2", "good", "--temp", "22"]) == 0
    assert main(["log", "result", "last", "good"]) == 0
    assert main(["log", "result", "9", "good"]) == 1
    capsys.readouterr()
    assert main(["log"]) == 0
    out = capsys.readouterr().out
    assert "worked:  2.4 s, 2.8 s" in out and "failed:  2 s" in out
    assert "exposure.normal_s = 2.6" in out and "under-exposure" in out


def test_usb_copy_is_logged(goo_files, tmp_path, monkeypatch):
    from gooslicer import usb
    drive = usb.Drive("/dev/sdz1", "/dev/sdz", tmp_path / "stick", "STICK", 10**9)
    (tmp_path / "stick").mkdir()
    monkeypatch.setattr(usb, "choose_drive", lambda where: drive)
    assert main(["usb", str(goo_files[0])]) == 0
    assert (tmp_path / "stick" / goo_files[0].name).exists()
    assert printlog.read()[-1].file == str(goo_files[0].resolve())
