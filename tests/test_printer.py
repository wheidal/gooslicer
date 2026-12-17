import pytest

from gooslicer import printer as pr
from gooslicer.camera import frame
from gooslicer.cli import main

from fake_printer import JPEG, MB, FakePrinter


@pytest.fixture
def fake():
    f = FakePrinter()
    yield f
    f.close()


def connect(fake):
    return pr.Printer("127.0.0.1", MB, port=fake.port, http_port=fake.http_port, timeout=3)


def test_discovery(fake):
    found = pr.discover("127.0.0.1", timeout=1, port=fake.udp_port)
    assert len(found) == 1 and found[0].mainboard_id == MB and "Mars 5 Ultra" in found[0].describe()


def test_status_upload_start_pause_stop(fake, tmp_path):
    goo = tmp_path / "part.goo"
    goo.write_bytes(bytes(range(256)) * 9000)  # over two upload chunks
    seen = []
    with connect(fake) as p:
        assert not p.status().busy and p.status().describe() == "idle"
        assert p.upload(goo, lambda d, t: seen.append(d)) == "part.goo"
        assert fake.files["part.goo"] == goo.read_bytes()
        assert seen[-1] == goo.stat().st_size and len(seen) == 3
        assert [f["name"] for f in p.files()] == ["/local/part.goo"]
        p.start("part.goo")
        st = p.status()
        assert st.busy and "printing part.goo: layer 10 of 100, 9 min left" in st.describe()
        with pytest.raises(pr.PrinterError, match="busy"):
            p.start("part.goo")  # not twice
        with pytest.raises(pr.PrinterError, match="busy"):
            p.upload(goo)  # nothing is sent while it prints
        p.pause()
        assert fake.print_state == 6
        p.resume()
        p.stop()
        assert not p.status().busy
        p.delete(["part.goo"])
        assert fake.files == {}


def test_waits_while_the_printer_takes_in_a_file(fake, tmp_path):
    """The real printer says "receiving a file" for seconds after an upload:
    the next upload, or starting the file just sent, waits for it."""
    a, b = tmp_path / "a.goo", tmp_path / "b.goo"
    a.write_bytes(b"a" * 1000)
    b.write_bytes(b"b" * 1000)
    with connect(fake) as p:
        p.upload(a)
        assert fake.machine == 2
        p.upload(b)
        p.start("b.goo")
    assert set(fake.files) >= {"a.goo", "b.goo"} and fake.printing.endswith("b.goo")


def test_start_a_missing_file_says_so(fake):
    with connect(fake) as p, pytest.raises(pr.PrinterError, match="file not found"):
        p.start("nothing.goo")


def test_camera(fake):
    with connect(fake) as p:
        url = p.camera_url()
    assert frame(url) == JPEG


def test_rtsp_camera_uses_ffmpeg(tmp_path, monkeypatch):
    """The Mars 5 Ultra streams RTSP: ffmpeg turns one frame into a JPEG,
    over UDP first because the printer refuses TCP."""
    log = tmp_path / "args"
    ffmpeg = tmp_path / "ffmpeg"
    ffmpeg.write_text("#!/bin/sh\n"
                      f"echo \"$@\" >> {log}\n"
                      "case \"$*\" in *udp*) echo 'Nonmatching transport' >&2; exit 1;; esac\n"
                      "printf '\\377\\330jpeg\\377\\331'\n")
    ffmpeg.chmod(0o755)
    monkeypatch.setenv("PATH", f"{tmp_path}:/usr/bin:/bin")
    assert frame("rtsp://10.0.0.9:554/video") == b"\xff\xd8jpeg\xff\xd9"
    tries = log.read_text().splitlines()
    assert ["udp" in tries[0], "tcp" in tries[1]] == [True, True]


def test_rtsp_camera_without_ffmpeg(tmp_path, monkeypatch):
    monkeypatch.setenv("PATH", str(tmp_path))
    with pytest.raises(pr.PrinterError, match="apt install ffmpeg"):
        frame("rtsp://10.0.0.9:554/video")


def test_no_printer_set_up():
    with pytest.raises(pr.PrinterError, match="printer find"):
        pr.connect_remembered()


@pytest.fixture
def remembered(fake, tmp_path):
    path = pr.config_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(f'address = "127.0.0.1"\nmainboard_id = "{MB}"\nport = {fake.port}\n'
                    f'http_port = {fake.http_port}\n')
    return fake


def test_cli_send_and_start(remembered, tmp_path, capsys):
    goo = tmp_path / "cube.goo"
    goo.write_bytes(b"x" * 1000)
    assert main(["printer", "status"]) == 0
    assert "idle" in capsys.readouterr().out
    # without a terminal it isn't started unless --yes
    assert main(["printer", "send", str(goo), "--start"]) == 0
    out = capsys.readouterr()
    assert "sent        cube.goo" in out.out and "not started" in out.out and remembered.machine != 1
    assert main(["printer", "start", "cube.goo", "--yes"]) == 0
    assert remembered.printing == "cube.goo"
    assert main(["printer", "stop"]) == 0  # asks: not stopped without a terminal
    assert remembered.machine == 1
    assert main(["printer", "stop", "--yes"]) == 0 and remembered.machine == 0
    assert main(["printer", "files"]) == 0
    assert "/local/cube.goo" in capsys.readouterr().out


def test_cli_camera_snapshot(remembered, tmp_path):
    shot = tmp_path / "shot.jpg"
    assert main(["printer", "camera", "--snapshot", str(shot)]) == 0
    assert shot.read_bytes() == JPEG


def test_status_details(remembered, capsys):
    """Everything the printer reports, in words: a faulty sensor, wear, the last print and why it failed."""
    assert main(["printer", "status", "--details"]) == 0
    out = capsys.readouterr().out
    assert "Mars 5 Ultra (ELEGOO)" in out and "V1.5.1, SDCP V3.0.0" in out
    assert "force sensor" in out and "calibration failed" in out and "tilt motor" in out
    assert "release film" in out and "6.8 GB" in out and "0 open of 2 allowed" in out
    assert "calibration-2.6s.goo (on the printer's memory)" in out and "failed, 412 of 1000 layers" in out
    assert "the model came off the plate" in out and "2.5 s exposure (32 s for 2 bottom layers)" in out


def test_details_keep_what_they_dont_know():
    from gooslicer.printer_info import details, format_details
    text = format_details(details(
        {"CurrentStatus": [1], "ReleaseFilm": 1200, "TempOfBox": 24.5, "TempTargetBox": 30, "NewThing": 7,
         "PrintInfo": {"Status": 3, "CurrentLayer": 50, "TotalLayer": 200, "CurrentTicks": 600000,
                       "TotalTicks": 2400000, "Filename": "/local/a.goo", "ErrorNumber": 5}},
        {"ReleaseFilmMax": 60000, "DevicesStatus": {"ZMotorStatus": 0, "LampStatus": 1}}))
    assert "a.goo (on the printer's memory)" in text and "50 of 200" in text and "30 min left" in text
    assert "exposing" in text and "the file is for another printer model" in text
    assert "24.5 °C, heating to 30 °C" in text and "1,200 of 60,000 lifts (2.0 %)" in text
    assert "Z motor" in text and "not connected" in text
    assert "LampStatus" in text and "NewThing" in text
