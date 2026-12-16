"""Editing resin profiles from the window.

Values are changed in the profile's TOML text line by line, so its comments
(where the numbers came from, calibration notes) are kept. Built-in profiles
are never changed: edits are saved as a profile of your own in
~/.config/gooslicer/resins/, which then takes the built-in one's place (or
under a new name).
"""

from __future__ import annotations

import re
from pathlib import Path

from .config import ProfileError, _find, resin_from_file

USER_DIR = Path.home() / ".config" / "gooslicer"

# (section, key, label, kind) of the values the editor shows. "" = top level.
RESIN_FIELDS = [
    ("", "name", "Name", str),
    ("", "layer_height_mm", "Layer height (mm)", float),
    ("", "bottom_layers", "Bottom layers", int),
    ("", "transition_layers", "Transition layers", int),
    ("exposure", "normal_s", "Exposure (s)", float),
    ("exposure", "bottom_s", "Bottom exposure (s)", float),
    ("wait", "after_retract_s", "Wait before exposure (s)", float),
    ("wait", "bottom_after_retract_s", "Bottom wait before exposure (s)", float),
    ("compensation", "xy_mm", "XY compensation (mm)", float),
    ("compensation", "elephant_foot_mm", "Elephant foot (mm)", float),
    ("compensation", "z_bleed_mm", "Light bleed (mm)", float),
    ("compensation", "shrink_xy_percent", "Shrinkage across (%)", float),
    ("compensation", "shrink_z_percent", "Shrinkage in height (%)", float),
    ("", "density_g_ml", "Density (g/ml)", float),
    ("", "bottle_g", "Bottle size (g)", float),
]

_SECTION = re.compile(r"^\s*\[([^\[\]]+)\]\s*(#.*)?$")
_KEY = re.compile(r"^(\s*)([A-Za-z0-9_\-]+)(\s*=\s*)(\"[^\"]*\"|[^#]*?)(\s*(#.*)?)$")


def _literal(value) -> str:
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, str):
        return '"' + value.replace("\\", "\\\\").replace('"', '\\"') + '"'
    if isinstance(value, float):
        return repr(round(value, 6))
    return str(value)


def read_values(text: str) -> dict[tuple[str, str], str]:
    """The current value text of every key the editor knows."""
    import tomllib
    d = tomllib.loads(text)
    out = {}
    for section, key, _, _ in RESIN_FIELDS:
        v = (d.get(section, {}) if section else d).get(key)
        out[(section, key)] = "" if v is None else str(v)
    return out


def update_text(text: str, values: dict[tuple[str, str], object]) -> str:
    """Set values in TOML text, keeping comments and layout. Keys not there yet
    are added at the end of their section (or a new section at the end).
    A commented-out section header (`# [dynamic]`) doesn't count as a section."""
    lines = text.splitlines()
    todo = dict(values)
    section = ""
    last_line: dict[str, int] = {"": -1}  # last key line (or header) of each section
    first_header = None
    for i, line in enumerate(lines):
        m = _SECTION.match(line)
        if m:
            section = m.group(1).strip()
            last_line[section] = i
            first_header = i if first_header is None else first_header
            continue
        m = _KEY.match(line)
        if m:
            last_line[section] = i
            k = (section, m.group(2))
            if k in todo:
                lines[i] = f"{m.group(1)}{m.group(2)}{m.group(3)}{_literal(todo.pop(k))}{m.group(5)}"
    # Keys that weren't there: insert after the section's last key, back to front
    # so earlier positions stay valid.
    inserts: dict[int, list[str]] = {}
    new_sections: dict[str, list[str]] = {}
    for (sec, key), value in todo.items():
        entry = f"{key} = {_literal(value)}"
        if sec in last_line:
            at = last_line[sec]
            if sec == "" and at == -1:
                at = (first_header - 1) if first_header is not None else len(lines) - 1
            inserts.setdefault(at, []).append(entry)
        else:
            new_sections.setdefault(sec, []).append(entry)
    for at in sorted(inserts, reverse=True):
        lines[at + 1:at + 1] = inserts[at]
    for sec, entries in new_sections.items():
        lines += ["", f"[{sec}]", *entries]
    return "\n".join(lines) + "\n"


def parse_field(kind, text: str):
    text = text.strip()
    if kind is str:
        return text
    try:
        return kind(text)
    except ValueError:
        raise ProfileError(f"'{text}' is not a {'whole ' if kind is int else ''}number") from None


def save_resin(base: str, new_name: str, values: dict[tuple[str, str], str],
               user_dir: Path = USER_DIR) -> Path:
    """Save `base` with these values changed as user_dir/resins/<new_name>.toml.
    The result is checked by loading it; nothing is written if it's invalid."""
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.\-]*", new_name):
        raise ProfileError(f"'{new_name}': use letters, digits, '.', '-' and '_' for a profile file name")
    kinds = {(s, k): kind for s, k, _, kind in RESIN_FIELDS}
    parsed = {k: parse_field(kinds[k], v) for k, v in values.items() if v.strip() != "" or kinds[k] is str}
    text = update_text(_find("resins", base).read_text(), parsed)
    dest = user_dir / "resins" / f"{new_name}.toml"
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(".toml.part")
    tmp.write_text(text)
    try:
        _check(tmp)
    except ProfileError as e:
        tmp.unlink(missing_ok=True)
        raise ProfileError(str(e).replace(f"{tmp}: ", "")) from None
    tmp.replace(dest)
    return dest


def _check(path: Path) -> None:
    """Load a profile file the way the slicer does (raises ProfileError if it's bad)."""
    resin_from_file(path, path.name.split(".")[0])
