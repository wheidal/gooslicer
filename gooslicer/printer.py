"""The printer over the network: Elegoo's SDCP V3 (the Mars 5 Ultra speaks it).

    discovery  UDP: send "M99999" to port 3000 (broadcast or one address); each
               printer answers with its name, address, mainboard ID and versions
    control    a WebSocket at ws://ADDRESS:3030/websocket. Requests carry a Cmd
               number and a RequestID; the printer answers on the topic
               sdcp/response/<mainboard>, and pushes sdcp/status/... and
               sdcp/attributes/... messages
    upload     HTTP POST http://ADDRESS:3030/uploadFile/upload, multipart, in
               1 MB chunks with the whole file's MD5; the printer stores it in
               its own memory (/local/)

The printer's address is remembered in ~/.config/gooslicer/printer.toml (by
`gooslicer printer find` or `gooslicer printer use ADDRESS`).

Nothing here starts, pauses or stops a print on its own: those are separate,
explicit calls, and starting refuses while the printer is busy.
"""

from __future__ import annotations

import hashlib
import json
import socket
import time
import urllib.error
import urllib.request
import uuid
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable

DISCOVERY_PORT = 3000
PORT = 3030
CHUNK = 1024 * 1024

# Cmd numbers
STATUS, ATTRIBUTES = 0, 1
START, PAUSE, STOP, RESUME = 128, 129, 130, 131
FILE_LIST, DELETE_FILES = 258, 259
HISTORY, TASK_DETAILS = 320, 321
VIDEO = 386

RECEIVING = 2
RECEIVING_WAIT_S = 30.0
MACHINE_STATES = {0: "idle", 1: "printing", 2: "receiving a file", 3: "testing exposure", 4: "testing devices"}
PRINT_STATES = {0: "idle", 1: "homing", 2: "lowering", 3: "exposing", 4: "lifting", 5: "pausing",
                6: "paused", 7: "stopping", 8: "stopped", 9: "finished", 10: "checking the file"}
ACK = {0: "ok", 1: "the printer is busy", 2: "file not found", 3: "the file's checksum is wrong",
       4: "the file can't be read", 5: "the file's resolution doesn't match the printer",
       6: "the printer doesn't know this file format", 7: "the file is for another printer model"}


class PrinterError(Exception):
    pass


@dataclass
class Found:
    address: str
    name: str
    mainboard_id: str
    firmware: str
    protocol: str

    def describe(self) -> str:
        return f"{self.name} at {self.address} (firmware {self.firmware}, SDCP {self.protocol})"


def discover(address: str = "255.255.255.255", timeout: float = 2.0, port: int = DISCOVERY_PORT) -> list[Found]:
    """Printers that answer discovery: all on the local network, or the one at address."""
    s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    s.setsockopt(socket.SOL_SOCKET, socket.SO_BROADCAST, 1)
    s.settimeout(0.3)
    found: dict[str, Found] = {}
    try:
        s.sendto(b"M99999", (address, port))
        end = time.time() + timeout
        while time.time() < end:
            try:
                data, (ip, _) = s.recvfrom(65536)
            except socket.timeout:
                continue
            try:
                d = json.loads(data)["Data"]
            except (ValueError, KeyError, TypeError):
                continue
            found[ip] = Found(d.get("MainboardIP", ip), d.get("Name") or d.get("MachineName", "printer"),
                              d.get("MainboardID", ""), d.get("FirmwareVersion", "?"), d.get("ProtocolVersion", "?"))
            if address != "255.255.255.255":
                break
    except OSError as e:
        raise PrinterError(f"can't search the network: {e}") from e
    finally:
        s.close()
    return list(found.values())


# ---- the remembered printer ------------------------------------------------

def config_path() -> Path:
    return Path.home() / ".config" / "gooslicer" / "printer.toml"


def remember(found: Found) -> Path:
    p = config_path()
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(f'# the printer gooslicer sends to (gooslicer printer find / use)\n'
                 f'address = "{found.address}"\nname = "{found.name}"\nmainboard_id = "{found.mainboard_id}"\n')
    return p


def remembered() -> dict | None:
    import tomllib
    p = config_path()
    if not p.is_file():
        return None
    try:
        return tomllib.loads(p.read_text())
    except (tomllib.TOMLDecodeError, OSError):
        return None


# ---- status ------------------------------------------------------------------

@dataclass
class Status:
    machine: int
    print_state: int | None = None
    filename: str = ""
    layer: int = 0
    layers: int = 0
    elapsed_ms: int = 0
    total_ms: int = 0
    uv_temp_c: float | None = None
    error: int = 0
    raw: dict = field(default_factory=dict)

    @property
    def busy(self) -> bool:
        return self.machine != 0

    def describe(self) -> str:
        if self.machine == 1 and self.print_state is not None:
            left = max(0, self.total_ms - self.elapsed_ms) / 60000
            when = f"{int(left // 60)} h {int(left % 60)} min left" if left >= 60 else f"{left:.0f} min left"
            state = PRINT_STATES.get(self.print_state, f"state {self.print_state}")
            return f"printing {self.filename}: layer {self.layer} of {self.layers}, {when} ({state})"
        text = MACHINE_STATES.get(self.machine, f"state {self.machine}")
        if self.machine == 0 and self.print_state == 9 and self.filename:
            text += f" (finished {self.filename})"
        if self.error:
            from .printer_info import PRINT_ERRORS
            text += f", error: {PRINT_ERRORS.get(self.error, f'code {self.error}')}"
        return text


def parse_status(msg: dict) -> Status:
    s = msg.get("Status", {})
    current = s.get("CurrentStatus", [0])
    machine = current[0] if isinstance(current, list) and current else int(current or 0)
    info = s.get("PrintInfo") or {}
    return Status(machine, info.get("Status"), info.get("Filename", ""), info.get("CurrentLayer", 0),
                  info.get("TotalLayer", 0), info.get("CurrentTicks", 0), info.get("TotalTicks", 0),
                  s.get("TempOfUVLED"), info.get("ErrorNumber", 0), s)


# ---- the connection --------------------------------------------------------------

class Printer:
    def __init__(self, address: str, mainboard_id: str = "", port: int = PORT, timeout: float = 8.0,
                 http_port: int | None = None):
        self.address, self.mainboard_id, self.port, self.timeout = address, mainboard_id, port, timeout
        self.http_port = http_port or port  # the same port on the printer; separate in the tests' fake
        self._ws = None
        self.last_status: Status | None = None
        self.last_attributes: dict | None = None

    # connection
    def __enter__(self) -> "Printer":
        self.connect()
        return self

    def __exit__(self, *exc) -> None:
        self.close()

    def connect(self) -> None:
        from websockets.sync.client import connect
        if not self.mainboard_id:
            found = discover(self.address, timeout=2)
            if not found:
                raise PrinterError(f"no printer answers at {self.address}")
            self.mainboard_id = found[0].mainboard_id
        import contextlib
        self._stack = contextlib.ExitStack()
        try:
            self._ws = self._stack.enter_context(connect(f"ws://{self.address}:{self.port}/websocket",
                                                         open_timeout=self.timeout, max_size=None,
                                                         # the printer stops answering pings while it
                                                         # takes in a file; requests have their own timeout
                                                         ping_interval=None, close_timeout=2))
        except (OSError, TimeoutError) as e:
            raise PrinterError(f"can't connect to the printer at {self.address}: {e}") from e

    def close(self) -> None:
        if self._ws is not None:
            self._stack.close()
            self._ws = None

    def _handle(self, msg: dict) -> None:
        topic = msg.get("Topic", "")
        if topic.startswith("sdcp/status/"):
            self.last_status = parse_status(msg)
        elif topic.startswith("sdcp/attributes/"):
            self.last_attributes = msg.get("Attributes", {})

    def request(self, cmd: int, data: dict | None = None, wait_for: str | None = None) -> dict:
        """Send a command; returns the response's data. wait_for: also wait for a
        pushed message whose topic starts with this (status, attributes)."""
        if self._ws is None:
            self.connect()
        rid = uuid.uuid4().hex
        self._ws.send(json.dumps({"Id": "", "Data": {"Cmd": cmd, "Data": data or {}, "RequestID": rid,
                                                     "MainboardID": self.mainboard_id,
                                                     "TimeStamp": int(time.time()), "From": 0},
                                  "Topic": f"sdcp/request/{self.mainboard_id}"}))
        response, pushed = None, wait_for is None
        end = time.time() + self.timeout
        while time.time() < end and (response is None or not pushed):
            try:
                raw = self._ws.recv(timeout=max(0.05, end - time.time()))
            except TimeoutError:
                break
            try:
                msg = json.loads(raw)
            except (ValueError, TypeError):
                continue
            self._handle(msg)
            if wait_for and msg.get("Topic", "").startswith(wait_for):
                pushed = True
            d = msg.get("Data")
            if isinstance(d, dict) and d.get("RequestID") == rid:
                response = d.get("Data") or {}
        if response is None:
            raise PrinterError(f"the printer didn't answer (command {cmd})")
        return response

    def _ok(self, response: dict, what: str) -> dict:
        ack = response.get("Ack", 0)
        if ack != 0:
            raise PrinterError(f"{what}: {ACK.get(ack, f'error {ack}')}")
        return response

    # reading
    def status(self) -> Status:
        self.request(STATUS, wait_for="sdcp/status/")
        if self.last_status is None:
            raise PrinterError("the printer sent no status")
        return self.last_status

    def attributes(self) -> dict:
        self.request(ATTRIBUTES, wait_for="sdcp/attributes/")
        return self.last_attributes or {}

    def history(self) -> list[str]:
        """The task ids of past prints (the Mars 5 Ultra lists the newest first)."""
        r = self._ok(self.request(HISTORY), "reading the print history")
        return list(r.get("HistoryData") or [])

    def tasks(self, ids: list[str]) -> list[dict]:
        """Details of past prints: file, times, result, slicing settings."""
        if not ids:
            return []
        r = self._ok(self.request(TASK_DETAILS, {"Id": list(ids)}), "reading the print history")
        return list(r.get("HistoryDetailList") or [])

    def last_print(self) -> dict | None:
        ids = self.history()
        # the spec doesn't say which end is newest: ask for both ends, keep the later
        found = self.tasks(list(dict.fromkeys(ids[:1] + ids[-1:])))
        return max(found, key=lambda t: t.get("BeginTime") or 0) if found else None

    def files(self, folder: str = "/local/") -> list[dict]:
        r = self._ok(self.request(FILE_LIST, {"Url": folder}), "listing files")
        return r.get("FileList", [])

    def ready(self, wait_s: float = RECEIVING_WAIT_S) -> Status:
        """The status once the printer is done taking in a file: it says
        "receiving a file" for several seconds after an upload has finished."""
        deadline = time.monotonic() + wait_s
        st = self.status()
        while st.machine == RECEIVING and time.monotonic() < deadline:
            time.sleep(1.0)
            st = self.status()
        return st

    # changing things
    def start(self, filename: str, start_layer: int = 0) -> None:
        """Start printing a file in the printer's memory (as files() names it, or a bare name)."""
        if self.ready().busy:
            raise PrinterError(f"the printer is busy: {self.last_status.describe()}")
        path = filename if filename.startswith("/") else f"/local/{filename}"
        self._ok(self.request(START, {"Filename": path, "StartLayer": start_layer}), "starting the print")

    def pause(self) -> None:
        self._ok(self.request(PAUSE), "pausing")

    def resume(self) -> None:
        self._ok(self.request(RESUME), "resuming")

    def stop(self) -> None:
        self._ok(self.request(STOP), "stopping")

    def delete(self, names: list[str]) -> None:
        paths = [n if n.startswith("/") else f"/local/{n}" for n in names]
        self._ok(self.request(DELETE_FILES, {"FileList": paths, "FolderList": []}), "deleting")

    def camera_url(self) -> str:
        """Turns the camera's video stream on; returns its address (RTSP on the Mars 5 Ultra)."""
        r = self._ok(self.request(VIDEO, {"Enable": 1}), "turning the camera on")
        url = r.get("VideoUrl", "")
        if not url:
            raise PrinterError("the printer gave no camera address")
        return url if "://" in url else f"http://{url}"

    def upload(self, path: Path, progress: Callable[[int, int], None] | None = None) -> str:
        """Send a print file to the printer's memory; returns the name it's stored under."""
        st = self.ready()
        if st.busy:
            raise PrinterError(f"the printer is busy: {st.describe()}")
        # a large file takes minutes: let go of the control connection meanwhile (request()
        # opens it again when it's next needed)
        self.close()
        return upload(self.address, path, progress, self.http_port)


def upload(address: str, path: Path, progress: Callable[[int, int], None] | None = None,
           port: int = PORT) -> str:
    data = Path(path).read_bytes()
    md5 = hashlib.md5(data).hexdigest()
    file_id = uuid.uuid4().hex
    url = f"http://{address}:{port}/uploadFile/upload"
    for offset in range(0, max(len(data), 1), CHUNK):
        chunk = data[offset:offset + CHUNK]
        fields = {"Check": "1", "S-File-MD5": md5, "Offset": str(offset), "Uuid": file_id,
                  "TotalSize": str(len(data))}
        body, ctype = _multipart(fields, Path(path).name, chunk)
        req = urllib.request.Request(url, data=body, method="POST", headers={"Content-Type": ctype})
        try:
            with urllib.request.urlopen(req, timeout=60) as r:
                reply = json.loads(r.read() or b"{}")
        except (urllib.error.URLError, OSError, ValueError) as e:
            raise PrinterError(f"sending {Path(path).name} failed: {e}") from e
        if not reply.get("success", False):
            raise PrinterError(f"the printer refused {Path(path).name}: {reply.get('messages') or reply}")
        if progress:
            progress(min(offset + CHUNK, len(data)), len(data))
    return Path(path).name


def _multipart(fields: dict[str, str], filename: str, content: bytes) -> tuple[bytes, str]:
    boundary = uuid.uuid4().hex
    parts = []
    for k, v in fields.items():
        parts.append(f'--{boundary}\r\nContent-Disposition: form-data; name="{k}"\r\n\r\n{v}\r\n'.encode())
    parts.append(f'--{boundary}\r\nContent-Disposition: form-data; name="File"; filename="{filename}"\r\n'
                 f'Content-Type: application/octet-stream\r\n\r\n'.encode() + content + b"\r\n")
    parts.append(f"--{boundary}--\r\n".encode())
    return b"".join(parts), f"multipart/form-data; boundary={boundary}"


def connect_remembered(address: str | None = None) -> Printer:
    """The printer at address, or the remembered one."""
    if address is None:
        saved = remembered()
        if not saved or not saved.get("address"):
            raise PrinterError("no printer set up yet: run `gooslicer printer find` "
                               "(or `gooslicer printer use ADDRESS`)")
        return Printer(saved["address"], saved.get("mainboard_id", ""), port=int(saved.get("port", PORT)),
                       http_port=saved.get("http_port"))
    return Printer(address)
