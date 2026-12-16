"""Turning sliced layers and profile settings into a .goo file's contents."""

from __future__ import annotations

import datetime as _dt
from typing import Any

import numpy as np

from . import __version__
from .config import Printer, Resin
from .estimate import LayerSettings
from .formats import goo
from .slice import Layer


def lcd_image(layer: Layer, printer: Printer) -> np.ndarray:
    """The full LCD frame for a layer, with the printer's mirroring applied."""
    img = layer.full_image(printer)
    if printer.mirror_x:
        img = img[:, ::-1]
    if printer.mirror_y:
        img = img[::-1, :]
    return img


def encode_layer(layer: Layer, printer: Printer) -> bytes:
    """GOO image data for a layer, encoded straight from its cropped mask."""
    region = layer.image()
    h, w = region.shape
    row0, col0 = layer.row0, layer.col0
    if printer.mirror_x:
        region, col0 = region[:, ::-1], printer.width - col0 - w
    if printer.mirror_y:
        region, row0 = region[::-1, :], printer.height - row0 - h
    return goo.encode_region(region, row0, col0, printer.width, printer.height)


def layer_definition(z_top_mm: float, ls: LayerSettings) -> dict[str, Any]:
    return {
        "pause_flag": 0,
        "pause_position_z_mm": z_top_mm,
        "position_z_mm": z_top_mm,
        "exposure_s": ls.exposure_s,
        "off_time_s": 0.0,
        "before_lift_s": ls.before_lift_s,
        "after_lift_s": ls.after_lift_s,
        "after_retract_s": ls.after_retract_s,
        "lift_distance_mm": ls.lift.distance_mm[0],
        "lift_speed": ls.lift.speed_mm_min[0],
        "second_lift_distance_mm": ls.lift.distance_mm[1],
        "second_lift_speed": ls.lift.speed_mm_min[1],
        "retract_distance_mm": ls.retract.distance_mm[0],
        "retract_speed": ls.retract.speed_mm_min[0],
        "second_retract_distance_mm": ls.retract.distance_mm[1],
        "second_retract_speed": ls.retract.speed_mm_min[1],
        "light_pwm": ls.light_pwm,
    }


def header_fields(printer: Printer, resin: Resin, layer_height: float, num_layers: int,
                  print_time_s: float, volume_mm3: float, antialias: int = 1) -> dict[str, Any]:
    r, w = resin, resin.wait
    volume_ml = volume_mm3 / 1000
    return {
        "version": "V3.0",
        "software_info": f"gooslicer v{__version__}",
        "software_version": f"v{__version__}",
        "file_time": _dt.datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "printer_name": printer.goo_printer_name,
        "printer_type": printer.goo_printer_name,
        "profile_name": r.name,
        "anti_aliasing_level": antialias if antialias > 1 else 0,
        "grey_level": 0,
        "blur_level": 0,
        "total_layers": num_layers,
        "x_resolution": printer.width,
        "y_resolution": printer.height,
        "x_mirror": printer.mirror_x,
        "y_mirror": printer.mirror_y,
        "x_size_mm": printer.build_volume_mm[0],
        "y_size_mm": printer.build_volume_mm[1],
        "z_size_mm": printer.build_volume_mm[2],
        "layer_thickness_mm": layer_height,
        "exposure_s": r.exposure_s,
        "exposure_delay_mode": True,  # use wait times (as CHITUBOX does)
        "turn_off_time_s": 0.0,
        "bottom_before_lift_s": w["bottom_before_lift_s"],
        "bottom_after_lift_s": w["bottom_after_lift_s"],
        "bottom_after_retract_s": w["bottom_after_retract_s"],
        "before_lift_s": w["before_lift_s"],
        "after_lift_s": w["after_lift_s"],
        "after_retract_s": w["after_retract_s"],
        "bottom_exposure_s": r.bottom_exposure_s,
        "bottom_layers": r.bottom_layers,
        "bottom_lift_distance_mm": r.bottom_lift.distance_mm[0],
        "bottom_lift_speed": r.bottom_lift.speed_mm_min[0],
        "lift_distance_mm": r.lift.distance_mm[0],
        "lift_speed": r.lift.speed_mm_min[0],
        "bottom_retract_distance_mm": r.bottom_retract.distance_mm[0],
        "bottom_retract_speed": r.bottom_retract.speed_mm_min[0],
        "retract_distance_mm": r.retract.distance_mm[0],
        "retract_speed": r.retract.speed_mm_min[0],
        "bottom_second_lift_distance_mm": r.bottom_lift.distance_mm[1],
        "bottom_second_lift_speed": r.bottom_lift.speed_mm_min[1],
        "second_lift_distance_mm": r.lift.distance_mm[1],
        "second_lift_speed": r.lift.speed_mm_min[1],
        "bottom_second_retract_distance_mm": r.bottom_retract.distance_mm[1],
        "bottom_second_retract_speed": r.bottom_retract.speed_mm_min[1],
        "second_retract_distance_mm": r.retract.distance_mm[1],
        "second_retract_speed": r.retract.speed_mm_min[1],
        "bottom_light_pwm": r.bottom_light_pwm,
        "light_pwm": r.light_pwm,
        "advance_mode": False,  # printer uses the header values (as CHITUBOX does)
        "printing_time_s": int(round(print_time_s)),
        "total_volume_mm3": volume_mm3,
        "total_weight_g": volume_ml * r.density_g_ml,
        "total_price": volume_ml / 1000 * r.price_per_liter,
        "price_unit": r.price_unit,
        "layer_content_offset": 0,  # filled in by the writer
        "gray_scale_level": True,  # pixel values 0x00-0xff
        "transition_layers": r.transition_layers,
    }
