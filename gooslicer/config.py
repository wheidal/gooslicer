"""Printer and resin profiles (TOML), with command-line overrides."""

from __future__ import annotations

import copy
import tomllib
from dataclasses import dataclass
from pathlib import Path
from typing import Any

BUILTIN_DIR = Path(__file__).parent / "profiles"


class ProfileError(Exception):
    pass


def search_dirs() -> list[Path]:
    """Profile folders, highest priority first."""
    return [Path.cwd() / "profiles", Path.home() / ".config" / "gooslicer", BUILTIN_DIR]


def _find(kind: str, name: str) -> Path:
    for d in search_dirs():
        p = d / kind / f"{name}.toml"
        if p.is_file():
            return p
    raise ProfileError(f"no {kind[:-1]} profile named {name!r} (see `gooslicer profiles`)")


def list_profiles(kind: str) -> dict[str, Path]:
    """Map profile name -> file, earlier search folders shadowing later ones."""
    found: dict[str, Path] = {}
    for d in search_dirs():
        for p in sorted((d / kind).glob("*.toml")):
            found.setdefault(p.stem, p)
    return found


def _load_toml(path: Path) -> dict[str, Any]:
    try:
        with path.open("rb") as f:
            return tomllib.load(f)
    except tomllib.TOMLDecodeError as e:
        raise ProfileError(f"{path}: {e}") from e


def _pair(data: dict, key: str, typ, path: Path) -> tuple:
    try:
        return tuple(typ(x) for x in data[key])
    except (KeyError, TypeError, ValueError) as e:
        raise ProfileError(f"{path}: missing or invalid {key!r}") from e


@dataclass(frozen=True)
class Printer:
    key: str
    name: str
    format: str
    resolution: tuple[int, int]  # (width, height) in pixels
    pixel_size_mm: tuple[float, float]  # (x, y)
    build_volume_mm: tuple[float, float, float]
    layer_height_range_mm: tuple[float, float]
    mirror_x: bool = False
    mirror_y: bool = False
    goo_printer_name: str = ""
    extra_layer_time_s: float = 0.0
    start_time_s: float = 0.0  # once per print: homing, settling

    @property
    def width(self) -> int:
        return self.resolution[0]

    @property
    def height(self) -> int:
        return self.resolution[1]


def load_printer(name: str) -> Printer:
    path = _find("printers", name)
    d = _load_toml(path)
    res = _pair(d, "resolution", int, path)
    px = _pair(d, "pixel_size_mm", float, path)
    vol = _pair(d, "build_volume_mm", float, path)
    if len(res) != 2 or len(px) != 2 or len(vol) != 3:
        raise ProfileError(f"{path}: resolution/pixel_size_mm need 2 values, build_volume_mm 3")
    lh_range = _pair(d, "layer_height_range_mm", float, path) if "layer_height_range_mm" in d else (0.01, 0.3)
    return Printer(
        key=name,
        name=str(d.get("name", name)),
        format=str(d.get("format", "goo")),
        resolution=res,  # type: ignore[arg-type]
        pixel_size_mm=px,  # type: ignore[arg-type]
        build_volume_mm=vol,  # type: ignore[arg-type]
        layer_height_range_mm=lh_range,  # type: ignore[arg-type]
        mirror_x=bool(d.get("mirror_x", False)),
        mirror_y=bool(d.get("mirror_y", False)),
        goo_printer_name=str(d.get("goo_printer_name", d.get("name", name))),
        extra_layer_time_s=float(d.get("extra_layer_time_s", 0.0)),
        start_time_s=float(d.get("start_time_s", 0.0)),
    )


@dataclass(frozen=True)
class Stages:
    """A two-stage move: distances in mm, speeds in mm/min. A 0 distance disables a stage."""

    distance_mm: tuple[float, float]
    speed_mm_min: tuple[float, float]

    def time_s(self) -> float:
        return sum(d / v * 60 for d, v in zip(self.distance_mm, self.speed_mm_min) if d > 0)


@dataclass(frozen=True)
class Dynamic:
    """Per-layer settings that follow the layer's area (bigger layers peel harder).

    Between area_low_mm2 and area_high_mm2, the wait before exposure grows by up
    to extra_wait_s and the first lift stage slows to lift_speed_factor x speed.
    """
    area_low_mm2: float
    area_high_mm2: float
    extra_wait_s: float
    lift_speed_factor: float

    def amount(self, area_mm2: float) -> float:
        """0 at or below area_low_mm2, 1 at or above area_high_mm2."""
        span = self.area_high_mm2 - self.area_low_mm2
        return min(1.0, max(0.0, (area_mm2 - self.area_low_mm2) / span))


@dataclass(frozen=True)
class Resin:
    key: str
    name: str
    placeholder: bool
    layer_height_mm: float
    bottom_layers: int
    transition_layers: int
    exposure_s: float
    bottom_exposure_s: float
    light_pwm: int
    bottom_light_pwm: int
    lift: Stages
    bottom_lift: Stages
    retract: Stages
    bottom_retract: Stages
    wait: dict[str, float]  # before_lift_s, after_lift_s, after_retract_s (+ bottom_ variants)
    density_g_ml: float
    price_per_liter: float  # only written into the print file's header (0 = not shown)
    price_unit: str
    bottle_g: float  # bottle size, for "x % of a bottle" (0 = not shown)
    data: dict[str, Any]  # the full profile as loaded
    xy_offset_mm: float = 0.0  # grow (+) or shrink (-) every layer's outline
    elephant_foot_mm: float = 0.0  # extra shrink of the bottom layers
    z_bleed_mm: float = 0.0  # how far light bleed thickens surfaces facing the plate
    shrink_xy_percent: float = 0.0  # curing shrinkage: models are scaled up to make up for it
    shrink_z_percent: float = 0.0
    dynamic: Dynamic | None = None


WAIT_KEYS = ("before_lift_s", "after_lift_s", "after_retract_s")


def parse_override(text: str) -> tuple[list[str], Any]:
    """Parse KEY=VALUE; VALUE is read as a TOML value, falling back to a string."""
    if "=" not in text:
        raise ProfileError(f"--set expects KEY=VALUE, got {text!r}")
    key, raw = text.split("=", 1)
    keys = key.strip().split(".")
    if not all(keys):
        raise ProfileError(f"bad key in --set {text!r}")
    try:
        value = tomllib.loads(f"v = {raw.strip()}")["v"]
    except tomllib.TOMLDecodeError:
        value = raw.strip()
    return keys, value


def apply_overrides(data: dict[str, Any], overrides: list[str]) -> dict[str, Any]:
    data = copy.deepcopy(data)
    for text in overrides:
        keys, value = parse_override(text)
        node = data
        for k in keys[:-1]:
            nxt = node.get(k)
            if not isinstance(nxt, dict):
                raise ProfileError(f"--set {text!r}: {k!r} is not a section of the resin profile")
            node = nxt
        if keys[-1] not in node:
            raise ProfileError(f"--set {text!r}: unknown setting {'.'.join(keys)!r}")
        node[keys[-1]] = value
    return data


def _get(d: dict, dotted: str, path: Path, default: Any = ...) -> Any:
    node: Any = d
    for k in dotted.split("."):
        if not isinstance(node, dict) or k not in node:
            if default is ...:
                raise ProfileError(f"{path}: missing setting {dotted!r}")
            return default
        node = node[k]
    return node


def _num(d: dict, dotted: str, path: Path, lo: float, hi: float, default: Any = ..., typ=float):
    v = _get(d, dotted, path, default)
    try:
        v = typ(v)
    except (TypeError, ValueError):
        raise ProfileError(f"{path}: {dotted!r} must be a number") from None
    if not lo <= v <= hi:
        raise ProfileError(f"{path}: {dotted!r} = {v} is outside {lo}..{hi}")
    return v


def _stages(d: dict, prefix: str, which: str, path: Path) -> Stages:
    dist = _get(d, f"{prefix}.{which}distance_mm", path)
    speed = _get(d, f"{prefix}.{which}speed_mm_min", path)
    try:
        dist = tuple(float(x) for x in dist)
        speed = tuple(float(x) for x in speed)
    except (TypeError, ValueError):
        raise ProfileError(f"{path}: {prefix}.{which}distance_mm/speed_mm_min must be lists of numbers") from None
    if len(dist) != 2 or len(speed) != 2:
        raise ProfileError(f"{path}: {prefix}.{which}distance_mm and speed_mm_min need 2 values (two stages)")
    for dd, v in zip(dist, speed):
        if dd < 0 or dd > 50 or (dd > 0 and not 1 <= v <= 1000):
            raise ProfileError(f"{path}: {prefix}.{which}: distance {dd} mm at {v} mm/min is out of range")
    return Stages(dist, speed)  # type: ignore[arg-type]


def load_resin(name: str, overrides: list[str] | None = None) -> Resin:
    return resin_from_file(_find("resins", name), name, overrides)


def resin_from_file(path: Path, name: str, overrides: list[str] | None = None) -> Resin:
    d = apply_overrides(_load_toml(path), overrides or [])
    return Resin(
        key=name,
        name=str(d.get("name", name)),
        placeholder=bool(d.get("placeholder", False)),
        layer_height_mm=_num(d, "layer_height_mm", path, 0.001, 1.0),
        bottom_layers=_num(d, "bottom_layers", path, 0, 1000, typ=int),
        transition_layers=_num(d, "transition_layers", path, 0, 1000, 0, typ=int),
        exposure_s=_num(d, "exposure.normal_s", path, 0.01, 600),
        bottom_exposure_s=_num(d, "exposure.bottom_s", path, 0.01, 600),
        light_pwm=_num(d, "exposure.light_pwm", path, 0, 255, 255, typ=int),
        bottom_light_pwm=_num(d, "exposure.bottom_light_pwm", path, 0, 255, 255, typ=int),
        lift=_stages(d, "lift", "", path),
        bottom_lift=_stages(d, "lift", "bottom_", path),
        retract=_stages(d, "retract", "", path),
        bottom_retract=_stages(d, "retract", "bottom_", path),
        wait={f"{pre}{k}": _num(d, f"wait.{pre}{k}", path, 0, 600, 0.0)
              for pre in ("", "bottom_") for k in WAIT_KEYS},
        density_g_ml=_num(d, "density_g_ml", path, 0.1, 10, 1.1),
        price_per_liter=_num(d, "price_per_liter", path, 0, 100000, 0.0),
        price_unit=str(d.get("price_unit", "$/L")),
        bottle_g=_num(d, "bottle_g", path, 0, 1e6, 0.0),
        data=d,
        xy_offset_mm=_num(d, "compensation.xy_mm", path, -0.5, 0.5, 0.0),
        elephant_foot_mm=_num(d, "compensation.elephant_foot_mm", path, 0.0, 1.0, 0.0),
        z_bleed_mm=_num(d, "compensation.z_bleed_mm", path, 0.0, 1.0, 0.0),
        shrink_xy_percent=_num(d, "compensation.shrink_xy_percent", path, -5.0, 5.0, 0.0),
        shrink_z_percent=_num(d, "compensation.shrink_z_percent", path, -5.0, 5.0, 0.0),
        dynamic=_dynamic(d, path),
    )


def _dynamic(d: dict, path: Path) -> Dynamic | None:
    if "dynamic" not in d:
        return None
    dyn = Dynamic(
        area_low_mm2=_num(d, "dynamic.area_low_mm2", path, 0, 1e6),
        area_high_mm2=_num(d, "dynamic.area_high_mm2", path, 0, 1e6),
        extra_wait_s=_num(d, "dynamic.extra_wait_s", path, 0, 60, 0.0),
        lift_speed_factor=_num(d, "dynamic.lift_speed_factor", path, 0.1, 1.0, 1.0),
    )
    if dyn.area_high_mm2 <= dyn.area_low_mm2:
        raise ProfileError(f"{path}: dynamic.area_high_mm2 must be larger than dynamic.area_low_mm2")
    return dyn
