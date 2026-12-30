"""Generation settings: greedy plus the temperature / top-p sampling grid."""
from __future__ import annotations

from dataclasses import dataclass

PHASES = ("greedy", "diagonal", "offdiagonal")


@dataclass(frozen=True)
class Setting:
    name: str
    temperature: float | None = None   # None = not sent (provider default)
    top_p: float | None = None
    greedy: bool = False


GREEDY = Setting("greedy", greedy=True)


def _fmt(v: float) -> str:
    return f"{v:g}"


def sampled(temperature: float | None, top_p: float | None) -> Setting:
    if temperature is None and top_p is None:
        raise ValueError("a sampled setting needs temperature and/or top_p")
    parts = []
    if temperature is not None:
        parts.append(f"t{_fmt(temperature)}")
    if top_p is not None:
        parts.append(f"p{_fmt(top_p)}")
    return Setting("_".join(parts), temperature, top_p)


def phase_settings(phase: str, grid: list[float], sampling: str = "both") -> list[Setting]:
    """Settings generated in `phase` for a model with the given sampling capability.

    sampling="both": the model accepts temperature and top_p together.
    sampling="single_axis": only one per request; the diagonal phase becomes a temperature-only
    sweep and the off-diagonal phase a top-p-only sweep.
    """
    if phase not in PHASES:
        raise ValueError(f"unknown phase {phase!r}; expected one of {PHASES}")
    if sampling not in ("both", "single_axis"):
        raise ValueError(f"unknown sampling mode {sampling!r}")
    if phase == "greedy":
        return [GREEDY]
    if sampling == "single_axis":
        if phase == "diagonal":
            return [sampled(v, None) for v in grid]
        return [sampled(None, v) for v in grid]
    if phase == "diagonal":
        return [sampled(v, v) for v in grid]
    return [sampled(t, p) for t in grid for p in grid if t != p]


def all_settings(grid: list[float], sampling: str = "both", phases=PHASES) -> list[Setting]:
    return [s for ph in phases for s in phase_settings(ph, grid, sampling)]


def parse_setting(name: str) -> Setting:
    """Inverse of Setting.name."""
    if name == "greedy":
        return GREEDY
    t = p = None
    for part in name.split("_"):
        if part.startswith("t"):
            t = float(part[1:])
        elif part.startswith("p"):
            p = float(part[1:])
        else:
            raise ValueError(f"bad setting name {name!r}")
    return sampled(t, p)
