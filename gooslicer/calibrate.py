"""Calibration test part and the arithmetic that turns measurements into settings.

The part (44 x 26 mm, about 6.5 mm tall) stands on a 2 mm base and has:

  XY square    10.00 x 10.00 mm block, measured with calipers -> XY offset
  base         44.00 mm long; its very bottom edge spreads -> elephant's foot
  bridge       1.00 mm thick bar over an 8 mm gap; light bleeding through the
               layers thickens its underside -> light bleed (Z overcure)
  holes        1, 1.5, 2, 3 mm through holes (vented by a groove in the base)
  pins         0.3 - 2 mm: the thinnest one standing is the smallest detail
  walls        0.2 - 0.6 mm thin walls
  gaps         0.1 - 0.5 mm slots: the narrowest one open shows over-exposure
  label        the exposure time, raised on the base (7-segment digits)

All features stay above the bottom layers except the base itself, so they
measure normal layers.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import trimesh

BASE = (44.0, 26.0, 2.0)  # x, y, z in mm; the base sits on the plate, centered
TOP = BASE[2]
SQUARE = 10.0
SQUARE_AT = (-15.5, 6.5)
FEATURE_H = 4.0
BAR_THICKNESS = 1.0
HOLES = (1.0, 1.5, 2.0, 3.0)
PINS = (0.3, 0.4, 0.5, 0.6, 0.8, 1.0, 1.5, 2.0)
WALLS = (0.2, 0.3, 0.4, 0.6)
GAPS = (0.1, 0.2, 0.3, 0.4, 0.5)


def _box(x0, x1, y0, y1, z0, z1) -> trimesh.Trimesh:
    b = trimesh.creation.box([x1 - x0, y1 - y0, z1 - z0])
    b.apply_translation([(x0 + x1) / 2, (y0 + y1) / 2, (z0 + z1) / 2])
    return b


def _cyl(x, y, d, z0, z1) -> trimesh.Trimesh:
    c = trimesh.creation.cylinder(radius=d / 2, height=z1 - z0, sections=96)
    c.apply_translation([x, y, (z0 + z1) / 2])
    return c


# 7-segment digits: segments a (top), b (top right), c, d (bottom), e, f (top left), g (middle).
_SEGMENTS = {
    "0": "abcdef", "1": "bc", "2": "abged", "3": "abgcd", "4": "fgbc",
    "5": "afgcd", "6": "afgedc", "7": "abc", "8": "abcdefg", "9": "abcdfg",
}


def _label(text: str, x0: float, y0: float, h: float, z0: float, z1: float) -> list[trimesh.Trimesh]:
    """Raised 7-segment text, lower left corner at (x0, y0), height h."""
    w, t, gap = h * 0.6, h * 0.14, h * 0.25
    parts, x = [], x0
    for ch in text:
        if ch == ".":
            parts.append(_box(x, x + t, y0, y0 + t, z0, z1))
            x += t + gap
            continue
        # Stencil style: horizontal segments stop short of the vertical ones, so no
        # digit has a closed loop (a closed loop would be a small suction cup).
        hx0, hx1 = x + 1.6 * t, x + w - 1.6 * t
        segs = {
            "a": (hx0, hx1, y0 + h - t, y0 + h), "d": (hx0, hx1, y0, y0 + t),
            "g": (hx0, hx1, y0 + (h - t) / 2, y0 + (h + t) / 2),
            "f": (x, x + t, y0 + h / 2, y0 + h), "e": (x, x + t, y0, y0 + h / 2),
            "b": (x + w - t, x + w, y0 + h / 2, y0 + h), "c": (x + w - t, x + w, y0, y0 + h / 2),
        }
        for s in _SEGMENTS[ch]:
            parts.append(_box(*segs[s], z0, z1))
        x += w + gap
    return parts


def calibration_part(label: str = "") -> trimesh.Trimesh:
    """The calibration part, standing on Z = 0 and centered on X/Y."""
    bx, by, bz = BASE
    solid = [_box(-bx / 2, bx / 2, -by / 2, by / 2, 0, bz)]
    cut = []
    z1 = TOP + FEATURE_H

    # XY square.
    sx, sy = SQUARE_AT
    solid.append(_box(sx - SQUARE / 2, sx + SQUARE / 2, sy - SQUARE / 2, sy + SQUARE / 2, TOP, z1))

    # Hole block with through holes, and a groove under the base that vents them.
    hy = 8.5
    solid.append(_box(-8, 12, hy - 3, hy + 3, TOP, z1))
    for hx, d in zip((-5.5, -2.0, 2.0, 7.0), HOLES):
        cut.append(_cyl(hx, hy, d, -1, z1 + 1))
    cut.append(_box(-5.5, bx / 2 + 1, hy - 0.4, hy + 0.4, -1, 0.6))

    # Gap block: slots right through it, open at both ends.
    gx0 = 13.5
    widths = sum(GAPS) + (len(GAPS) + 1) * 1.0
    solid.append(_box(gx0, gx0 + widths, 3.0, 11.5, TOP, TOP + 3))
    x = gx0 + 1.0
    for g in GAPS:
        cut.append(_box(x, x + g, 2.0, 12.5, TOP, TOP + 4))
        x += g + 1.0

    # Bridge: two posts and a 1 mm bar across an 8 mm gap.
    solid.append(_box(-21, -19, -8.5, -5.5, TOP, z1))
    solid.append(_box(-11, -9, -8.5, -5.5, TOP, z1))
    solid.append(_box(-21, -9, -8.5, -5.5, z1, z1 + BAR_THICKNESS))

    # Pins and thin walls.
    for x, d in zip((-6.0, -4.5, -3.0, -1.5, 0.2, 2.2, 4.7, 7.7), PINS):
        solid.append(_cyl(x, -9.0, d, TOP, TOP + 3))
    for x, t in zip((12.0, 14.0, 16.0, 18.0), WALLS):
        solid.append(_box(x - t / 2, x + t / 2, -11.5, -6.5, TOP, TOP + 3))

    if label:
        solid += _label(label, -6.0, -4.0, 4.0, TOP - 0.01, TOP + 0.6)

    part = trimesh.boolean.union(solid, engine="manifold")
    if cut:
        part = trimesh.boolean.difference([part, trimesh.boolean.union(cut, engine="manifold")],
                                          engine="manifold")
    return part


def exposure_series(normal_s: float, count: int = 5) -> list[float]:
    """Exposure times around the profile's value: about -20% to +30%, rounded to 0.1 s."""
    factors = np.linspace(0.8, 1.3, count) if count > 1 else np.array([1.0])
    values = sorted({round(float(normal_s * f), 1) for f in factors})
    return [v for v in values if v > 0]


@dataclass
class Results:
    xy_mm: float | None = None
    elephant_foot_mm: float | None = None
    bleed_mm: float | None = None
    shrink_xy_percent: float | None = None
    shrink_z_percent: float | None = None
    notes: list[str] | None = None


def compute(square_mm: tuple[float, float] | None = None, base_mm: float | None = None,
            bar_mm: float | None = None, layer_height_mm: float = 0.05,
            base_top_mm: float | None = None, height_mm: float | None = None) -> Results:
    """Settings from caliper readings of a part printed WITHOUT compensation.

    square_mm:   the 10 mm square measured across X and Y.
    base_mm:     the 44 mm base measured along X at its very bottom edge.
    bar_mm:      the 1 mm bridge bar's thickness in the middle of the span.
    base_top_mm: the 44 mm base measured along X near its top edge (above the
                 elephant's foot). With the square, separates shrinkage (in
                 proportion to size) from edge growth (the same at any size):
                 square = 10 (1 - k) + 2 g, base = 44 (1 - k) + 2 g.
    height_mm:   the square block's height above the plate (6 mm nominal).
    """
    r, notes = Results(), []
    k = 0.0  # shrinkage, as a fraction
    if square_mm:
        sq = float(np.mean(square_mm))
        if base_top_mm is not None:
            k = 1 - (base_top_mm - sq) / (BASE[0] - SQUARE)
            r.shrink_xy_percent = round(k * 100, 2)
            notes.append(f"the resin shrinks {k * 100:.2f} % across: compensation.shrink_xy_percent = "
                         f"{r.shrink_xy_percent}")
        grow = (sq - SQUARE * (1 - k)) / 2  # how much each edge grew
        r.xy_mm = round(-grow, 3)
        notes.append(f"each edge grew {grow * 1000:+.0f} µm: compensation.xy_mm = {r.xy_mm}")
    elif base_top_mm is not None:
        notes.append("--base-top needs --square as well (two sizes tell shrinkage from edge growth)")
    if height_mm is not None:
        kz = 1 - height_mm / (TOP + FEATURE_H)
        r.shrink_z_percent = round(kz * 100, 2)
        notes.append(f"the part came out {kz * 100:.2f} % short: compensation.shrink_z_percent = "
                     f"{r.shrink_z_percent} (rough: the first layers' squash counts too)")
    if base_mm is not None:
        if base_top_mm is not None:
            foot = (base_mm - base_top_mm) / 2
        else:
            foot = (base_mm - BASE[0] * (1 - k)) / 2 + (r.xy_mm or 0.0)
        r.elephant_foot_mm = round(max(foot, 0.0), 3)
        notes.append(f"the bottom edge sticks out {foot * 1000:.0f} µm more than the rest: "
                     f"compensation.elephant_foot_mm = {r.elephant_foot_mm}")
    if bar_mm is not None:
        r.bleed_mm = round(bar_mm - BAR_THICKNESS, 3)
        layers = r.bleed_mm / layer_height_mm
        notes.append(f"surfaces facing the plate grow {r.bleed_mm * 1000:.0f} µm (~{layers:.1f} layers) "
                     f"from light bleeding through: compensation.z_bleed_mm = {max(r.bleed_mm, 0.0)}")
    r.notes = notes
    return r


INSTRUCTIONS = """\
How to use the calibration prints
=================================

Print every file in this folder, one at a time, at the same resin temperature
(write it down: exposure depends on it). They print without any compensation.
Wash and cure them the way you normally do, then:

1. Exposure: pick the print where
   - the 0.1-0.2 mm gaps are open (too long an exposure closes them first),
   - the thin pins and walls stand, at least down to 0.4-0.5 mm,
   - the edges are sharp and the holes are round.
   Under-exposed: pins and walls missing, soft or layered surfaces.
   Over-exposed: gaps closed, rounded edges, holes small.
   Put that exposure in the resin profile as exposure.normal_s.

2. On the print with the chosen exposure, measure with calipers:
   - the 10 mm square, across X and across Y (the big block on the left),
   - the base's length (44 mm nominal) at its very bottom edge,
   - the bridge bar's thickness (1 mm nominal) in the middle of the span,
   - optional, for shrinkage: the base's length again near its TOP edge, and
     the height of the 10 mm square's block above the plate (6 mm nominal).

3. Turn the measurements into settings:

     gooslicer calibrate --square 10.08,10.06 --base 44.31 --bar 1.18 \
                         --base-top 44.02 --height 5.98

   and put the lines it prints into the resin profile's [compensation] table.

Holes (1, 1.5, 2, 3 mm): try drill bits or pins in them; after the XY
compensation they should fit their size.
"""
