"""Elegoo GOO format (V3.0), per Elegoo's "Goo Format Spec V1.2".

All numbers are big-endian. File layout:
    header | layer (definition, data size, image data, delimiter) * N | ending string
"""

from __future__ import annotations

import struct
from dataclasses import dataclass
from pathlib import Path
from typing import Any, BinaryIO, Iterator

import numpy as np

MAGIC = b"\x07\x00\x00\x00\x44\x4c\x50\x00"
ENDING = b"\x00\x00\x00" + MAGIC
DELIMITER = b"\r\n"
IMAGE_MAGIC = 0x55
SMALL_PREVIEW = (116, 116)
BIG_PREVIEW = (290, 290)


class GooError(Exception):
    pass


# (name, struct code). "Ns" = fixed-length string. Preview images are handled separately.
HEADER_A = [
    ("version", "4s"),
    ("magic_raw", "8s"),
    ("software_info", "32s"),
    ("software_version", "24s"),
    ("file_time", "24s"),
    ("printer_name", "32s"),
    ("printer_type", "32s"),
    ("profile_name", "32s"),
    ("anti_aliasing_level", "h"),
    ("grey_level", "h"),
    ("blur_level", "h"),
]
HEADER_B = [
    ("total_layers", "i"),
    ("x_resolution", "H"),
    ("y_resolution", "H"),
    ("x_mirror", "?"),
    ("y_mirror", "?"),
    ("x_size_mm", "f"),
    ("y_size_mm", "f"),
    ("z_size_mm", "f"),
    ("layer_thickness_mm", "f"),
    ("exposure_s", "f"),
    ("exposure_delay_mode", "?"),  # True: "static time" (wait times); False: "turn off time"
    ("turn_off_time_s", "f"),
    ("bottom_before_lift_s", "f"),
    ("bottom_after_lift_s", "f"),
    ("bottom_after_retract_s", "f"),
    ("before_lift_s", "f"),
    ("after_lift_s", "f"),
    ("after_retract_s", "f"),
    ("bottom_exposure_s", "f"),
    ("bottom_layers", "i"),
    ("bottom_lift_distance_mm", "f"),
    ("bottom_lift_speed", "f"),  # mm/min
    ("lift_distance_mm", "f"),
    ("lift_speed", "f"),
    ("bottom_retract_distance_mm", "f"),
    ("bottom_retract_speed", "f"),
    ("retract_distance_mm", "f"),
    ("retract_speed", "f"),
    ("bottom_second_lift_distance_mm", "f"),
    ("bottom_second_lift_speed", "f"),
    ("second_lift_distance_mm", "f"),
    ("second_lift_speed", "f"),
    ("bottom_second_retract_distance_mm", "f"),
    ("bottom_second_retract_speed", "f"),
    ("second_retract_distance_mm", "f"),
    ("second_retract_speed", "f"),
    ("bottom_light_pwm", "h"),
    ("light_pwm", "h"),
    ("advance_mode", "?"),  # True: printer uses the per-layer definitions
    ("printing_time_s", "i"),
    ("total_volume_mm3", "f"),
    ("total_weight_g", "f"),
    ("total_price", "f"),
    ("price_unit", "8s"),
    ("layer_content_offset", "i"),
    ("gray_scale_level", "?"),  # False: gray 0x0-0xf; True: 0x0-0xff
    ("transition_layers", "h"),
]
LAYER_DEF = [
    ("pause_flag", "h"),
    ("pause_position_z_mm", "f"),
    ("position_z_mm", "f"),
    ("exposure_s", "f"),
    ("off_time_s", "f"),
    ("before_lift_s", "f"),
    ("after_lift_s", "f"),
    ("after_retract_s", "f"),
    ("lift_distance_mm", "f"),
    ("lift_speed", "f"),
    ("second_lift_distance_mm", "f"),
    ("second_lift_speed", "f"),
    ("retract_distance_mm", "f"),
    ("retract_speed", "f"),
    ("second_retract_distance_mm", "f"),
    ("second_retract_speed", "f"),
    ("light_pwm", "h"),
]


def _struct(fields: list[tuple[str, str]]) -> struct.Struct:
    return struct.Struct(">" + "".join(code for _, code in fields))


S_HEADER_A = _struct(HEADER_A)
S_HEADER_B = _struct(HEADER_B)
S_LAYER_DEF = _struct(LAYER_DEF)
PREVIEW_BYTES = [w * h * 2 for w, h in (SMALL_PREVIEW, BIG_PREVIEW)]
HEADER_SIZE = S_HEADER_A.size + PREVIEW_BYTES[0] + 2 + PREVIEW_BYTES[1] + 2 + S_HEADER_B.size


def _unpack(s: struct.Struct, fields, data: bytes) -> dict[str, Any]:
    out = {}
    for (name, code), v in zip(fields, s.unpack(data)):
        if name.endswith("_raw"):
            pass
        elif code.endswith("s"):
            v = v.split(b"\0", 1)[0].decode("utf-8", "replace")
        out[name] = v
    return out


def _read_exact(f: BinaryIO, n: int, what: str) -> bytes:
    data = f.read(n)
    if len(data) != n:
        raise GooError(f"file ends early while reading {what}")
    return data


def rgb565_to_rgb(data: bytes, size: tuple[int, int]) -> np.ndarray:
    v = np.frombuffer(data, dtype=">u2").reshape(size[1], size[0]).astype(np.uint32)
    r = (v >> 11) & 0x1F
    g = (v >> 5) & 0x3F
    b = v & 0x1F
    return np.stack([(r * 255 + 15) // 31, (g * 255 + 31) // 63, (b * 255 + 15) // 31], axis=-1).astype(np.uint8)


@dataclass
class GooLayer:
    index: int
    definition: dict[str, Any]
    data: bytes  # encoded image, including the 0x55 magic and checksum


@dataclass
class GooHeader:
    fields: dict[str, Any]
    small_preview: np.ndarray  # (116, 116, 3) RGB
    big_preview: np.ndarray  # (290, 290, 3) RGB


def read_header(f: BinaryIO) -> GooHeader:
    a = _unpack(S_HEADER_A, HEADER_A, _read_exact(f, S_HEADER_A.size, "header"))
    if a.pop("magic_raw") != MAGIC or not a["version"].startswith("V3"):
        raise GooError("not a GOO V3 file (bad version or magic)")
    small = _read_exact(f, PREVIEW_BYTES[0], "small preview")
    if _read_exact(f, 2, "delimiter") != DELIMITER:
        raise GooError("bad delimiter after small preview")
    big = _read_exact(f, PREVIEW_BYTES[1], "big preview")
    if _read_exact(f, 2, "delimiter") != DELIMITER:
        raise GooError("bad delimiter after big preview")
    b = _unpack(S_HEADER_B, HEADER_B, _read_exact(f, S_HEADER_B.size, "header"))
    return GooHeader({**a, **b}, rgb565_to_rgb(small, SMALL_PREVIEW), rgb565_to_rgb(big, BIG_PREVIEW))


def iter_layers(f: BinaryIO, header: GooHeader) -> Iterator[GooLayer]:
    f.seek(header.fields["layer_content_offset"])
    for i in range(header.fields["total_layers"]):
        d = _unpack(S_LAYER_DEF, LAYER_DEF, _read_exact(f, S_LAYER_DEF.size, f"layer {i} definition"))
        if _read_exact(f, 2, "delimiter") != DELIMITER:
            raise GooError(f"layer {i}: bad delimiter after layer definition")
        (size,) = struct.unpack(">i", _read_exact(f, 4, f"layer {i} data size"))
        data = _read_exact(f, size, f"layer {i} image")
        if _read_exact(f, 2, "delimiter") != DELIMITER:
            raise GooError(f"layer {i}: bad delimiter after image data")
        yield GooLayer(i, d, data)


def read_file(path: str | Path) -> tuple[GooHeader, list[GooLayer], bytes]:
    """Read a whole .goo file: header, layers (still encoded) and the ending bytes."""
    with open(path, "rb") as f:
        header = read_header(f)
        layers = list(iter_layers(f, header))
        ending = f.read()
    return header, layers, ending


def checksum(payload: bytes) -> int:
    """Bitwise NOT of the byte sum, low 8 bits (confirmed on Elegoo's own files)."""
    return ~sum(payload) & 0xFF


def decode_image(data: bytes, width: int, height: int) -> np.ndarray:
    """Decode one layer's RLE image data into a (height, width) uint8 array."""
    if not data or data[0] != IMAGE_MAGIC:
        raise GooError("image data does not start with 0x55")
    if checksum(data[1:-1]) != data[-1]:
        raise GooError("image checksum mismatch")
    total = width * height
    values = []
    lengths = []
    prev = 0
    pos, end = 1, len(data) - 1
    while pos < end:
        b0 = data[pos]
        kind = b0 >> 6
        if kind == 0b10:  # diff from the previous pixel value
            diff = b0 & 0x0F
            if b0 & 0x20:
                diff = -diff
            if b0 & 0x10:
                run = data[pos + 1]
                pos += 2
            else:
                run = 1
                pos += 1
            prev = prev + diff
        else:
            if kind == 0b00:
                prev = 0
                pos += 1
            elif kind == 0b11:
                prev = 0xFF
                pos += 1
            else:  # 0b01: gray value in the next byte
                prev = data[pos + 1]
                pos += 2
            nbytes = (b0 >> 4) & 0x03
            run = b0 & 0x0F
            for k in range(nbytes):  # extra length bytes are the high-order digits
                run |= data[pos + k] << (4 + 8 * (nbytes - 1 - k))
            pos += nbytes
        values.append(prev)
        lengths.append(run)
    if sum(lengths) != total:
        raise GooError(f"image has {sum(lengths)} pixels, expected {total}")
    return np.repeat(np.array(values, dtype=np.uint8), lengths).reshape(height, width)


def encode_runs(values: np.ndarray, lengths: np.ndarray) -> bytes:
    """Encode runs of pixel values (whole image, in order) into layer image data.

    Written like CHITUBOX: "all 0x00", "all 0xff" and gray-value chunks with the
    shortest length field; diff chunks are never used. Vectorized: one numpy
    pass instead of a Python call per run.
    """
    values = np.asarray(values, dtype=np.uint8)
    lengths = np.asarray(lengths, dtype=np.int64)
    if len(values) == 0:
        raise GooError("empty image")
    max_run = (1 << 28) - 1
    if lengths.max() > max_run:  # only possible on LCDs above 268M pixels
        reps = -(-lengths // max_run)
        idx = np.repeat(np.arange(len(lengths)), reps)
        first = np.r_[0, np.cumsum(reps)[:-1]]
        part = np.arange(len(idx)) - np.repeat(first, reps)
        lengths = np.minimum(lengths[idx] - part * max_run, max_run)
        values = values[idx]
    kind = np.where(values == 0, 0, np.where(values == 0xFF, 3, 1)).astype(np.int64)
    nb = np.select([lengths < 1 << 4, lengths < 1 << 12, lengths < 1 << 20], [0, 1, 2], 3)
    gray = (kind == 1).astype(np.int64)
    size = 1 + gray + nb
    off = 1 + np.r_[0, np.cumsum(size)[:-1]]  # after the 0x55 marker
    out = np.zeros(int(size.sum()) + 2, dtype=np.uint8)
    out[0] = IMAGE_MAGIC
    out[off] = (kind << 6) | (nb << 4) | (lengths & 0x0F)
    g = gray == 1
    out[off[g] + 1] = values[g]
    high = lengths >> 4  # length bits above the low nibble, big-endian over nb bytes
    for k in range(3):
        m = nb > k
        out[off[m] + 1 + gray[m] + k] = (high[m] >> (8 * (nb[m] - 1 - k))) & 0xFF
    out[-1] = ~int(out[1:-1].sum(dtype=np.uint64)) & 0xFF
    return out.tobytes()


def _merge_runs(starts: np.ndarray, values: np.ndarray, total: int) -> tuple[np.ndarray, np.ndarray]:
    """Drop empty runs and join neighbours with the same value; returns (values, lengths)."""
    lengths = np.diff(np.r_[starts, total])
    keep = lengths > 0
    starts, values = starts[keep], values[keep]
    new = np.r_[True, values[1:] != values[:-1]]
    starts, values = starts[new], values[new]
    return values, np.diff(np.r_[starts, total])


def encode_image(img: np.ndarray) -> bytes:
    """Encode a full (height, width) uint8 image."""
    flat = np.ascontiguousarray(img, dtype=np.uint8).ravel()
    if flat.size == 0:
        raise GooError("empty image")
    starts = np.r_[0, np.flatnonzero(flat[1:] != flat[:-1]) + 1]
    return encode_runs(flat[starts], np.diff(np.r_[starts, flat.size]))


def encode_region(region: np.ndarray, row0: int, col0: int, width: int, height: int) -> bytes:
    """Encode a full width x height image that is black except for `region` at (row0, col0).

    Gives exactly the same bytes as encode_image() on the full image, without
    building it (a full Mars 5 Ultra frame is 37 MB).
    """
    h, w = region.shape
    if h == 0 or w == 0 or not region.any():
        return encode_runs(np.zeros(1, np.uint8), np.array([width * height]))
    if row0 < 0 or col0 < 0 or row0 + h > height or col0 + w > width:
        raise GooError("region lies outside the image")
    padded = np.zeros((h, w + 2), dtype=np.uint8)  # black column each side
    padded[:, 1:-1] = region
    r, j = np.nonzero(padded[:, 1:] != padded[:, :-1])
    starts = np.r_[0, (row0 + r) * width + col0 + j]
    values = np.r_[np.uint8(0), padded[r, j + 1]]
    vals, lengths = _merge_runs(starts, values, width * height)
    return encode_runs(vals, lengths)


# ---------------------------------------------------------------- writing

def rgb_to_rgb565(img: np.ndarray, size: tuple[int, int]) -> bytes:
    if img.shape[:2] != (size[1], size[0]):
        raise GooError(f"preview must be {size[0]}x{size[1]}")
    rgb = img[..., :3].astype(np.uint16)
    v = ((rgb[..., 0] >> 3) << 11) | ((rgb[..., 1] >> 2) << 5) | (rgb[..., 2] >> 3)
    return v.astype(">u2").tobytes()


FULL_WIDTH_FIELDS = {"version"}


def _pack(s: struct.Struct, fields: list[tuple[str, str]], values: dict[str, Any]) -> bytes:
    out = []
    for name, code in fields:
        v = values[name]
        if code.endswith("s"):
            n = int(code[:-1])
            if isinstance(v, str):
                v = v.encode("utf-8")
                # Text fields keep a terminating NUL; the version fills its 4 bytes ("V3.0").
                v = v[:n] if name in FULL_WIDTH_FIELDS else v[: n - 1]
            v = v.ljust(n, b"\0")
        out.append(v)
    return s.pack(*out)


def pack_header(fields: dict[str, Any], small_preview: np.ndarray, big_preview: np.ndarray) -> bytes:
    a = dict(fields, magic_raw=MAGIC)
    data = (
        _pack(S_HEADER_A, HEADER_A, a)
        + rgb_to_rgb565(small_preview, SMALL_PREVIEW) + DELIMITER
        + rgb_to_rgb565(big_preview, BIG_PREVIEW) + DELIMITER
        + _pack(S_HEADER_B, HEADER_B, fields)
    )
    assert len(data) == HEADER_SIZE
    return data


class GooWriter:
    """Streams a .goo file: header placeholder, layers one by one, then the final header.

    Use as a context manager; call add_layer() for each layer in order and
    finish(fields) with the complete header fields. If finish() isn't reached,
    the partial file is deleted.
    """

    def __init__(self, path: str | Path):
        self.path = Path(path)
        self.tmp = self.path.with_name(self.path.name + ".part")
        self.f: BinaryIO | None = None
        self.count = 0

    def __enter__(self) -> "GooWriter":
        self.f = open(self.tmp, "wb")
        self.f.write(b"\0" * HEADER_SIZE)
        return self

    def add_layer(self, definition: dict[str, Any], image: np.ndarray) -> None:
        self.add_encoded_layer(definition, encode_image(image))

    def add_encoded_layer(self, definition: dict[str, Any], data: bytes) -> None:
        assert self.f is not None
        self.f.write(_pack(S_LAYER_DEF, LAYER_DEF, definition) + DELIMITER)
        self.f.write(struct.pack(">i", len(data)) + data + DELIMITER)
        self.count += 1

    def finish(self, fields: dict[str, Any], small_preview: np.ndarray, big_preview: np.ndarray) -> None:
        assert self.f is not None
        if fields["total_layers"] != self.count:
            raise GooError(f"header says {fields['total_layers']} layers, wrote {self.count}")
        fields = dict(fields, layer_content_offset=HEADER_SIZE)
        self.f.write(ENDING)
        self.f.seek(0)
        self.f.write(pack_header(fields, small_preview, big_preview))
        self.f.close()
        self.f = None
        self.tmp.replace(self.path)

    def __exit__(self, *exc) -> None:
        if self.f is not None:  # finish() wasn't called: discard the partial file
            self.f.close()
            self.tmp.unlink(missing_ok=True)
