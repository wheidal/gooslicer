import pytest

from gooslicer import usb


def devices(mount):
    return [
        {"name": "nvme0n1", "path": "/dev/nvme0n1", "pkname": None, "type": "disk", "rm": False,
         "hotplug": False, "tran": "nvme", "mountpoints": [None]},
        {"name": "nvme0n1p2", "path": "/dev/nvme0n1p2", "pkname": "nvme0n1", "type": "part", "rm": False,
         "hotplug": False, "tran": None, "mountpoints": ["/"]},
        {"name": "loop0", "path": "/dev/loop0", "pkname": None, "type": "loop", "rm": False,
         "hotplug": False, "tran": None, "mountpoints": ["/snap/core/1"]},
        {"name": "sdb", "path": "/dev/sdb", "pkname": None, "type": "disk", "rm": True,
         "hotplug": True, "tran": "usb", "mountpoints": [None]},
        {"name": "sdb1", "path": "/dev/sdb1", "pkname": "sdb", "type": "part", "rm": True,
         "hotplug": True, "tran": None, "mountpoints": [str(mount)], "fstype": "vfat",
         "label": "PRINTS", "fsavail": "1000000"},
    ]


def test_finds_only_the_usb_stick(tmp_path):
    drives = usb.find_drives(devices(tmp_path))
    assert len(drives) == 1
    d = drives[0]
    assert d.device == "/dev/sdb1" and d.disk == "/dev/sdb" and d.label == "PRINTS"
    assert d.mountpoint == tmp_path and d.free_bytes == 1_000_000


def test_copy(tmp_path):
    stick = tmp_path / "stick"
    stick.mkdir()
    f = tmp_path / "rook.goo"
    f.write_bytes(b"x" * 5000)
    d = usb.find_drives(devices(stick))[0]
    dest = usb.copy_to(f, d)
    assert dest == stick / "rook.goo" and dest.read_bytes() == f.read_bytes()
    assert not (stick / "rook.goo.part").exists()
    big = tmp_path / "big.goo"
    big.write_bytes(b"x" * 2_000_000)
    with pytest.raises(usb.UsbError, match="needs"):
        usb.copy_to(big, d)


def test_choose(tmp_path, monkeypatch):
    monkeypatch.setattr(usb, "_lsblk", lambda: devices(tmp_path))
    assert usb.choose_drive().label == "PRINTS"
    assert usb.choose_drive("PRINTS").mountpoint == tmp_path
    with pytest.raises(usb.UsbError, match="no USB drive found matching"):
        usb.choose_drive("OTHER")
    monkeypatch.setattr(usb, "_lsblk", lambda: devices(tmp_path)[:3])
    with pytest.raises(usb.UsbError, match="plug one in"):
        usb.choose_drive()


def test_slice_to_usb(tmp_path, monkeypatch):
    import trimesh
    from gooslicer.cli import main
    stick = tmp_path / "stick"
    stick.mkdir()
    stl = tmp_path / "c.stl"
    trimesh.creation.box([5, 5, 1]).export(stl)
    monkeypatch.setattr(usb, "find_drives", lambda devs=None: [usb.Drive("/dev/sdb1", "/dev/sdb", stick, "S", None)])
    assert main(["slice", str(stl), "-o", str(tmp_path / "c.goo"), "--no-checks", "--to-usb"]) == 0
    assert (stick / "c.goo").read_bytes() == (tmp_path / "c.goo").read_bytes()
