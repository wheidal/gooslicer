"""A pretend SDCP printer for the tests: the WebSocket control, the chunked
upload with its MD5 check, discovery over UDP, and an MJPEG camera."""

from __future__ import annotations

import hashlib
import json
import socket
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

from websockets.sync.server import serve

MB = "fakeboard0001"
JPEG = b"\xff\xd8\xff\xe0fakejpeg\xff\xd9"


# as the real Mars 5 Ultra (firmware V1.5.1) sends them
ATTRIBUTES = {
    "Name": "Mars 5 Ultra", "MachineName": "Mars 5 Ultra", "BrandName": "ELEGOO",
    "ProtocolVersion": "V3.0.0", "FirmwareVersion": "V1.5.1", "Resolution": "8520x4320",
    "XYZsize": "218.88x128.88x220", "MainboardIP": "127.0.0.1", "MainboardID": MB, "SDCPStatus": 0,
    "MaximumCloudSDCPSercicesAllowed": 0, "NumberOfCloudSDCPServicesConnected": 0,
    "NumberOfVideoStreamConnected": 0, "MaximumVideoStreamAllowed": 2, "NetworkStatus": "wlan",
    "UsbDiskStatus": 0, "Capabilities": ["FILE_TRANSFER", "PRINT_CONTROL", "VIDEO_STREAM"],
    "SupportFileType": ["CTB", "GOO"],
    "DevicesStatus": {"TempSensorStatusOfUVLED": 1, "LCDStatus": 1, "SgStatus": 2, "ZMotorStatus": 1,
                      "RotateMotorStatus": 1, "RelaseFilmState": 1},
    "ReleaseFilmMax": 60000, "CameraStatus": 1, "RemainingMemory": 6775373824,
    "TLPNoCapPos": 50, "TLPStartCapPos": 30, "TLPInterLayers": 10,
}
HISTORY = [{  # newest first, as the real printer lists them
    "TaskName": "/media/mmcblk0p3/calibration-2.6s.goo", "BeginTime": 1797515402, "EndTime": 1797516822,
    "TaskStatus": 2, "AlreadyPrintLayer": 412, "TaskId": "task-0002", "ErrorStatusReason": 8,
    "TimeLapseVideoStatus": 0, "TimeLapseVideoUrl": "",
    "SliceInformation": {"layer_height": 0.05, "total_layer_numbers": 1000, "volume": 11.7,
                         "normal_layer_exposure_time": 2500, "bottom_layer_exposure_time": 32000,
                         "bottom_layer_numbers": 2, "print_time": 5881},
}, {
    "TaskName": "/media/sda1/Printing Test//ROOK.goo", "BeginTime": 1797463742, "EndTime": 1797471672,
    "TaskStatus": 1, "AlreadyPrintLayer": 1000, "TaskId": "task-0001", "ErrorStatusReason": 0,
    "TimeLapseVideoStatus": 0, "TimeLapseVideoUrl": "",
    "SliceInformation": {"layer_height": 0.05, "total_layer_numbers": 1000, "volume": 11.7,
                         "normal_layer_exposure_time": 2500, "bottom_layer_exposure_time": 32000,
                         "bottom_layer_numbers": 2, "print_time": 5881},
}]


class FakePrinter:
    def __init__(self):
        self.files: dict[str, bytes] = {}
        self.machine = 0  # idle
        self.print_state = 0
        self.printing = ""
        self.log: list[int] = []  # commands received
        self._partial: dict[str, dict] = {}
        self.http = ThreadingHTTPServer(("127.0.0.1", 0), self._handler())
        self.http_port = self.http.server_address[1]
        self.ws = serve(self._session, "127.0.0.1", 0)
        self.port = self.ws.socket.getsockname()[1]
        self.udp = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        self.udp.bind(("127.0.0.1", 0))
        self.udp.settimeout(0.2)
        self.udp_port = self.udp.getsockname()[1]
        self._running = True
        for target in (self.http.serve_forever, self.ws.serve_forever, self._discovery):
            threading.Thread(target=target, daemon=True).start()

    def close(self):
        self._running = False
        self.http.shutdown()
        self.ws.shutdown()
        self.udp.close()

    # discovery
    def _discovery(self):
        while self._running:
            try:
                data, addr = self.udp.recvfrom(100)
            except (socket.timeout, OSError):
                continue
            if data == b"M99999":
                self.udp.sendto(json.dumps({"Id": "x", "Data": {
                    "Name": "Mars 5 Ultra", "MachineName": "Mars 5 Ultra", "BrandName": "ELEGOO",
                    "MainboardIP": "127.0.0.1", "MainboardID": MB, "ProtocolVersion": "V3.0.0",
                    "FirmwareVersion": "V1.5.1"}}).encode(), addr)

    # control
    def status_msg(self):
        return {"Status": {"CurrentStatus": [self.machine], "TempOfUVLED": 30.5, "PrintInfo": {
            "Status": self.print_state, "CurrentLayer": 10 if self.machine else 0, "TotalLayer": 100,
            "CurrentTicks": 60000, "TotalTicks": 600000, "ErrorNumber": 0, "Filename": self.printing}},
            "MainboardID": MB, "TimeStamp": int(time.time()), "Topic": f"sdcp/status/{MB}"}

    def _session(self, ws):
        for raw in ws:
            msg = json.loads(raw)
            d = msg["Data"]
            cmd, data = d["Cmd"], d.get("Data", {})
            self.log.append(cmd)
            reply = {"Ack": 0}
            if cmd == 258:
                folder = data.get("Url", "/local/")
                reply["FileList"] = [{"name": f"{folder}{n}", "type": 1, "usedSize": len(b)}
                                     for n, b in self.files.items()] if folder == "/local/" else []
            elif cmd == 128:
                name = data["Filename"].removeprefix("/local/")
                if self.machine != 0:
                    reply["Ack"] = 1
                elif name not in self.files:
                    reply["Ack"] = 2
                else:
                    self.machine, self.print_state, self.printing = 1, 3, name
            elif cmd == 129:
                self.print_state = 6
            elif cmd == 131:
                self.print_state = 3
            elif cmd == 130:
                self.machine, self.print_state = 0, 8
            elif cmd == 259:
                for p in data.get("FileList", []):
                    self.files.pop(p.removeprefix("/local/"), None)
            elif cmd == 320:
                reply["HistoryData"] = [t["TaskId"] for t in HISTORY]
            elif cmd == 321:
                reply["HistoryDetailList"] = [t for t in HISTORY if t["TaskId"] in data.get("Id", [])]
            elif cmd == 386:
                reply["VideoUrl"] = f"127.0.0.1:{self.http_port}/video"
            ws.send(json.dumps({"Id": "x", "Data": {"Cmd": cmd, "Data": reply, "RequestID": d["RequestID"],
                                                    "MainboardID": MB, "TimeStamp": int(time.time())},
                                "Topic": f"sdcp/response/{MB}"}))
            if cmd == 0:
                ws.send(json.dumps(self.status_msg()))
            if cmd == 1:
                ws.send(json.dumps({"Attributes": ATTRIBUTES, "Topic": f"sdcp/attributes/{MB}"}))

    # upload and camera
    def _handler(self):
        fake = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *a):
                pass

            def do_GET(self):
                if self.path != "/video":
                    self.send_error(404)
                    return
                self.send_response(200)
                self.send_header("Content-Type", "multipart/x-mixed-replace; boundary=frame")
                self.end_headers()
                for _ in range(2):
                    self.wfile.write(b"--frame\r\nContent-Type: image/jpeg\r\n\r\n" + JPEG + b"\r\n")

            def do_POST(self):
                body = self.rfile.read(int(self.headers["Content-Length"]))
                boundary = self.headers["Content-Type"].split("boundary=")[1].encode()
                fields, content, filename = {}, b"", ""
                for part in body.split(b"--" + boundary)[1:-1]:
                    head, _, value = part.strip(b"\r\n").partition(b"\r\n\r\n")
                    name = head.split(b'name="')[1].split(b'"')[0].decode()
                    if name == "File":
                        filename = head.split(b'filename="')[1].split(b'"')[0].decode()
                        content = value
                    else:
                        fields[name] = value.decode()
                f = fake._partial.setdefault(fields["Uuid"], {"data": bytearray()})
                assert int(fields["Offset"]) == len(f["data"])
                f["data"] += content
                ok = True
                if len(f["data"]) == int(fields["TotalSize"]):
                    ok = hashlib.md5(f["data"]).hexdigest() == fields["S-File-MD5"]
                    if ok:
                        fake.files[filename] = bytes(f["data"])
                        # like the real printer: "receiving a file" for a moment after
                        fake.machine = 2
                        threading.Timer(0.6, lambda: setattr(fake, "machine", 0)).start()
                reply = json.dumps({"code": "000000" if ok else "error", "messages": None, "data": {},
                                    "success": ok}).encode()
                self.send_response(200)
                self.send_header("Content-Length", str(len(reply)))
                self.end_headers()
                self.wfile.write(reply)

        return Handler
