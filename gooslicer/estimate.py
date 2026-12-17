"""Per-layer print settings, print time and resin estimates."""

from __future__ import annotations

from dataclasses import dataclass

from .config import Printer, Resin, Stages


@dataclass(frozen=True)
class LayerSettings:
    exposure_s: float
    light_pwm: int
    before_lift_s: float
    after_lift_s: float
    after_retract_s: float
    lift: Stages
    retract: Stages


def layer_settings(index: int, resin: Resin, area_mm2: float | None = None) -> LayerSettings:
    """Settings for one layer: bottom layers, then transition layers, then normal layers.

    Transition exposure steps down from the bottom exposure by
    (bottom - normal) / (bottom_layers + transition_layers + 1) per layer. This
    reproduces CHITUBOX's values in Elegoo's ROOK.goo (2 bottom, 5 transition);
    one file can't tell this formula apart from others, so it's unconfirmed.

    With a [dynamic] table in the resin profile and the layer's area, normal and
    transition layers get a longer wait before exposure and a slower first lift.
    """
    w = resin.wait
    if index < resin.bottom_layers:
        return LayerSettings(
            resin.bottom_exposure_s, resin.bottom_light_pwm,
            w["bottom_before_lift_s"], w["bottom_after_lift_s"], w["bottom_after_retract_s"],
            resin.bottom_lift, resin.bottom_retract,
        )
    exposure = resin.exposure_s
    k = index - resin.bottom_layers + 1  # 1-based position within the transition layers
    if k <= resin.transition_layers:
        step = (resin.bottom_exposure_s - resin.exposure_s) / (
            resin.bottom_layers + resin.transition_layers + 1
        )
        exposure = resin.bottom_exposure_s - k * step
    after_retract, lift = w["after_retract_s"], resin.lift
    if resin.dynamic and area_mm2 is not None:
        t = resin.dynamic.amount(area_mm2)
        after_retract += t * resin.dynamic.extra_wait_s
        factor = 1 - t * (1 - resin.dynamic.lift_speed_factor)
        speeds = list(lift.speed_mm_min)
        speeds[0] = round(speeds[0] * factor, 2)
        lift = Stages(lift.distance_mm, tuple(speeds))
    return LayerSettings(
        exposure, resin.light_pwm,
        w["before_lift_s"], w["after_lift_s"], round(after_retract, 3),
        lift, resin.retract,
    )


def layer_time_s(ls: LayerSettings, printer: Printer) -> float:
    return (
        ls.exposure_s + ls.before_lift_s + ls.after_lift_s + ls.after_retract_s
        + ls.lift.time_s() + ls.retract.time_s() + printer.extra_layer_time_s
    )


def print_time_s(num_layers: int, resin: Resin, printer: Printer,
                 areas_mm2: list[float] | None = None) -> float:
    if num_layers <= 0:
        return 0.0
    return printer.start_time_s + sum(
        layer_time_s(layer_settings(i, resin, areas_mm2[i] if areas_mm2 else None), printer)
        for i in range(num_layers))


def format_duration(seconds: float) -> str:
    m = round(seconds / 60)
    return f"{m // 60} h {m % 60:02d} min" if m >= 60 else f"{m} min"
