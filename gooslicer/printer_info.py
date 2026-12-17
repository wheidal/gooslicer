"""Everything the printer reports about itself, in words: `gooslicer printer status --details`.

The meanings come from the SDCP V3.0.0 specification
(github.com/cbd-tech/SDCP-Smart-Device-Control-Protocol-V3.0.0). Fields a printer
doesn't send are left out; fields this module doesn't know are listed under
"Other", so nothing the printer says is hidden.
"""

from __future__ import annotations

import time

from .printer import MACHINE_STATES, PRINT_STATES

# PrintInfo.ErrorNumber: why a file couldn't be printed
PRINT_ERRORS = {0: "none", 1: "the file's checksum is wrong", 2: "the file can't be read",
                3: "the file's resolution doesn't match the printer", 4: "the file's format is unknown",
                5: "the file is for another printer model"}

# ErrorStatusReason in the print history: why a print ended
PRINT_CAUSES = {
    0: "none", 1: "over-temperature", 2: "the force sensor's calibration failed",
    3: "resin level low", 4: "the print needs more resin than the vat holds", 5: "no resin detected",
    6: "something foreign detected in the vat", 7: "auto-levelling failed",
    8: "the model came off the plate", 9: "the force sensor isn't connected",
    10: "the LCD screen's connection is faulty", 11: "the release film has reached its lift count",
    12: "the USB stick was removed", 13: "the X motor failed", 14: "the Z motor failed",
    15: "resin level too high", 16: "resin level too low", 17: "homing failed",
    18: "a model was left on the plate: clean it and start again", 19: "print error",
    20: "a motor moved abnormally", 21: "no model detected", 22: "the model is warping",
    23: "Y homing failed", 24: "the file is faulty", 25: "camera error", 26: "network error",
    27: "can't connect to the server", 28: "the printer isn't linked to the app",
    29: "check the automatic resin feeder", 30: "the resin container is running low",
    31: "the automatic resin feeder isn't connected", 32: "the resin feeder timed out",
    33: "the vat's temperature sensor isn't connected", 34: "the vat is too hot",
}

TASK_RESULTS = {0: "other", 1: "completed", 2: "failed", 3: "stopped"}
TIMELAPSE_VIDEO = {0: "none taken", 1: "ready", 2: "deleted", 3: "being made", 4: "making it failed"}

CONNECTED = {0: "not connected", 1: "ok"}
DEVICES = [  # DevicesStatus field, name, meaning of the values
    ("TempSensorStatusOfUVLED", "UV light temperature sensor", {0: "not connected", 1: "ok", 2: "faulty"}),
    ("LCDStatus", "LCD screen", CONNECTED),
    ("SgStatus", "force sensor", {0: "not connected", 1: "ok", 2: "calibration failed"}),
    ("ZMotorStatus", "Z motor", CONNECTED),
    ("XMotorStatus", "X motor", CONNECTED),
    ("RotateMotorStatus", "tilt motor", CONNECTED),
    ("RelaseFilmState", "release film", {0: "faulty", 1: "ok"}),
    ("ReleaseFilmState", "release film", {0: "faulty", 1: "ok"}),
]

STATUS_KNOWN = {"CurrentStatus", "PreviousStatus", "PrintScreen", "ReleaseFilm", "TempOfUVLED",
                "TimeLapseStatus", "TempOfBox", "TempTargetBox", "PrintInfo"}
PRINT_INFO_KNOWN = {"Status", "CurrentLayer", "TotalLayer", "CurrentTicks", "TotalTicks", "Filename",
                    "ErrorNumber", "TaskId"}
ATTRIBUTES_KNOWN = {"Name", "MachineName", "BrandName", "ProtocolVersion", "FirmwareVersion", "Resolution",
                    "XYZsize", "MainboardIP", "MainboardID", "SDCPStatus", "MaximumCloudSDCPSercicesAllowed",
                    "NumberOfCloudSDCPServicesConnected", "NumberOfVideoStreamConnected",
                    "MaximumVideoStreamAllowed", "NetworkStatus", "UsbDiskStatus", "Capabilities",
                    "SupportFileType", "DevicesStatus", "ReleaseFilmMax", "TempOfUVLEDMax", "CameraStatus",
                    "RemainingMemory", "TLPNoCapPos", "TLPStartCapPos", "TLPInterLayers"}

Section = tuple[str, list[tuple[str, str]]]


def duration(ms: float) -> str:
    minutes = round(ms / 60000)
    return f"{minutes // 60} h {minutes % 60} min" if minutes >= 60 else f"{minutes} min"


def _name(value, table: dict, what: str = "code") -> str:
    return table.get(value, f"{what} {value}")


def _first(value):
    return value[0] if isinstance(value, list) and value else value


def _where(path: str) -> str:
    """Where a printer file lives, from the path the printer gives."""
    if path.startswith(("/media/sd", "/usb/")):
        return "the USB stick"
    if path.startswith(("/local/", "/media/mmc")):
        return "the printer's memory"
    return ""


def _file(path: str) -> str:
    name = path.rstrip("/").rsplit("/", 1)[-1]
    where = _where(path)
    return f"{name} (on {where})" if where else name


def _size(n: float) -> str:
    for unit in ("bytes", "kB", "MB", "GB", "TB"):
        if n < 1000 or unit == "TB":
            return f"{n:.0f} {unit}" if unit == "bytes" else f"{n:.1f} {unit}"
        n /= 1000
    return ""


def _when(seconds: float, fmt: str = "%-d %b %H:%M") -> str:
    return time.strftime(fmt, time.localtime(seconds))


def details(status: dict, attributes: dict, files: list[dict] | None = None,
            usb_files: list[dict] | None = None, last_print: dict | None = None) -> list[Section]:
    """The printer's report in sections of (label, value): status and attributes
    are the printer's raw Status and Attributes objects."""
    a, s = attributes or {}, status or {}
    info = s.get("PrintInfo") or {}
    out: list[Section] = []

    # the printer
    rows = []
    if a.get("FirmwareVersion") or a.get("ProtocolVersion"):
        rows.append(("firmware", f"{a.get('FirmwareVersion', '?')}, SDCP {a.get('ProtocolVersion', '?')}"))
    if a.get("NetworkStatus"):
        rows.append(("network", {"wlan": "Wi-Fi", "eth": "Ethernet"}.get(a["NetworkStatus"], a["NetworkStatus"])))
    if a.get("MainboardID"):
        rows.append(("mainboard", a["MainboardID"]))
    if a.get("Resolution"):
        rows.append(("screen", a["Resolution"].replace("x", " x ") + " pixels"))
    if a.get("XYZsize"):
        rows.append(("size it reports", a["XYZsize"].replace("x", " x ") + " mm"))
    if a.get("SupportFileType"):
        rows.append(("file types", ", ".join(a["SupportFileType"])))
    if a.get("Capabilities"):
        rows.append(("can do", ", ".join(c.lower().replace("_", " ") for c in a["Capabilities"])))
    if "SDCPStatus" in a or "NumberOfCloudSDCPServicesConnected" in a:
        cloud = a.get("NumberOfCloudSDCPServicesConnected", 0)
        most = a.get("MaximumCloudSDCPSercicesAllowed")
        rows.append(("cloud", f"{cloud} connected" + (f" of {most} allowed" if most else "")))
    name = a.get("Name") or a.get("MachineName") or "Printer"
    brand = f" ({a['BrandName']})" if a.get("BrandName") else ""
    at = f" at {a['MainboardIP']}" if a.get("MainboardIP") else ""
    out.append((f"{name}{brand}{at}", rows))

    # what it's doing
    rows = []
    machine = _first(s.get("CurrentStatus", 0)) or 0
    rows.append(("state", _name(machine, MACHINE_STATES, "state")))
    if "PreviousStatus" in s:
        rows.append(("before that", _name(_first(s["PreviousStatus"]), MACHINE_STATES, "state")))
    if machine == 1 or info.get("TotalLayer"):
        if info.get("Filename"):
            rows.append(("file", _file(info["Filename"])))
        if info.get("Status") is not None:
            rows.append(("step", _name(info["Status"], PRINT_STATES, "step")))
        if info.get("TotalLayer"):
            rows.append(("layer", f"{info.get('CurrentLayer', 0)} of {info['TotalLayer']}"))
        if info.get("TotalTicks"):
            done, total = info.get("CurrentTicks", 0), info["TotalTicks"]
            rows.append(("time", f"{duration(done)} of {duration(total)}, {duration(max(0, total - done))} left"))
        if info.get("TaskId"):
            rows.append(("task", info["TaskId"]))
    if info.get("ErrorNumber"):
        rows.append(("error", _name(info["ErrorNumber"], PRINT_ERRORS)))
    out.append(("Now", rows))

    # temperatures and wear
    rows = []
    if s.get("TempOfUVLED") is not None:
        most = f" (its limit is {a['TempOfUVLEDMax']:.0f} °C)" if a.get("TempOfUVLEDMax") else ""
        rows.append(("UV light", f"{s['TempOfUVLED']:.1f} °C{most}"))
    if s.get("TempOfBox") is not None:
        target = f", heating to {s['TempTargetBox']:.0f} °C" if s.get("TempTargetBox") else ""
        rows.append(("inside", f"{s['TempOfBox']:.1f} °C{target}"))
    if s.get("ReleaseFilm") is not None:
        used, most = s["ReleaseFilm"], a.get("ReleaseFilmMax")
        if most:
            rows.append(("release film", f"{used:,} of {most:,} lifts ({100 * used / most:.1f} %), "
                                         f"{max(0, most - used):,} left"))
        else:
            rows.append(("release film", f"{used:,} lifts"))
    if s.get("PrintScreen") is not None:
        rows.append(("LCD screen", f"{s['PrintScreen'] / 3600:.1f} h of exposure"))
    if rows:
        out.append(("Temperature and wear", rows))

    # hardware checks
    devices = a.get("DevicesStatus") or {}
    rows = [(label, _name(devices[key], values, "code")) for key, label, values in DEVICES if key in devices]
    rows += [(key, str(v)) for key, v in devices.items() if key not in {d[0] for d in DEVICES}]
    if rows:
        out.append(("Hardware checks", rows))

    # storage
    rows = []
    if a.get("RemainingMemory") is not None:
        rows.append(("free memory", _size(a["RemainingMemory"])))
    if files is not None:
        prints = [f for f in files if f.get("type", 1) == 1]
        rows.append(("in memory", f"{len(prints)} file{'s' if len(prints) != 1 else ''}"))
    if "UsbDiskStatus" in a:
        stick = "inserted" if a["UsbDiskStatus"] else "not inserted"
        if a["UsbDiskStatus"] and usb_files is not None:
            stick += f", {len(usb_files)} file{'s' if len(usb_files) != 1 else ''} and folders at the top"
        rows.append(("USB stick", stick))
    if rows:
        out.append(("Storage", rows))

    # camera
    rows = []
    if "CameraStatus" in a:
        rows.append(("camera", "connected" if a["CameraStatus"] else "not connected"))
    if "NumberOfVideoStreamConnected" in a:
        most = a.get("MaximumVideoStreamAllowed")
        rows.append(("video streams", f"{a['NumberOfVideoStreamConnected']} open"
                                      + (f" of {most} allowed" if most else "")))
    if "TimeLapseStatus" in s:
        lapse = "on" if s["TimeLapseStatus"] else "off"
        if a.get("TLPInterLayers"):
            lapse += f"; a picture every {a['TLPInterLayers']} layers"
        rows.append(("time-lapse", lapse))
    if a.get("TLPStartCapPos") is not None or a.get("TLPNoCapPos") is not None:
        rows.append(("time-lapse heights", f"starts at {a.get('TLPStartCapPos', '?')} mm, "
                                           f"none past {a.get('TLPNoCapPos', '?')} mm"))
    if rows:
        out.append(("Camera", rows))

    # the last print
    if last_print:
        out.append(("Last print", last_print_rows(last_print)))

    # anything else it said
    rows = [(k, str(v)) for k, v in s.items() if k not in STATUS_KNOWN]
    rows += [(k, str(v)) for k, v in info.items() if k not in PRINT_INFO_KNOWN]
    rows += [(k, str(v)) for k, v in a.items() if k not in ATTRIBUTES_KNOWN]
    if rows:
        out.append(("Other", rows))
    return out


def last_print_rows(task: dict) -> list[tuple[str, str]]:
    rows = []
    if task.get("TaskName"):
        rows.append(("file", _file(task["TaskName"])))
    begin, end = task.get("BeginTime"), task.get("EndTime")
    if begin:
        span = _when(begin)
        if end and end >= begin:
            same_day = _when(begin, "%x") == _when(end, "%x")
            span += f" to {_when(end, '%H:%M' if same_day else '%-d %b %H:%M')} ({duration((end - begin) * 1000)})"
        rows.append(("when", span))
    sliced = task.get("SliceInformation") or {}
    layers = sliced.get("total_layer_numbers")
    result = _name(task.get("TaskStatus"), TASK_RESULTS, "result")
    if task.get("AlreadyPrintLayer") is not None:
        result += f", {task['AlreadyPrintLayer']} of {layers} layers" if layers else \
            f", {task['AlreadyPrintLayer']} layers"
    rows.append(("result", result))
    if task.get("ErrorStatusReason"):
        rows.append(("why it ended", _name(task["ErrorStatusReason"], PRINT_CAUSES)))
    if sliced:
        parts = []
        if sliced.get("layer_height"):
            parts.append(f"{sliced['layer_height']:.3g} mm layers")
        if sliced.get("normal_layer_exposure_time"):
            exposure = f"{sliced['normal_layer_exposure_time'] / 1000:g} s exposure"
            if sliced.get("bottom_layer_exposure_time"):
                exposure += (f" ({sliced['bottom_layer_exposure_time'] / 1000:g} s for "
                             f"{sliced.get('bottom_layer_numbers', '?')} bottom layers)")
            parts.append(exposure)
        if sliced.get("volume"):
            parts.append(f"{sliced['volume']:.1f} ml")
        if sliced.get("print_time"):
            parts.append(f"estimated {duration(sliced['print_time'] * 1000)}")
        if parts:
            rows.append(("sliced as", ", ".join(parts)))
    if task.get("TimeLapseVideoStatus") is not None:
        video = _name(task["TimeLapseVideoStatus"], TIMELAPSE_VIDEO, "status")
        if task.get("TimeLapseVideoUrl"):
            video += f": {task['TimeLapseVideoUrl']}"
        rows.append(("time-lapse video", video))
    if task.get("Thumbnail"):
        rows.append(("picture", task["Thumbnail"]))
    return rows


def format_details(sections: list[Section]) -> str:
    width = max((len(label) for _, rows in sections for label, _ in rows), default=0) + 2
    lines = []
    for title, rows in sections:
        if lines:
            lines.append("")
        lines.append(title)
        lines += [f"  {label:<{width}}{value}" for label, value in rows]
    return "\n".join(lines)
