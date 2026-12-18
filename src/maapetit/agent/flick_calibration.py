"""Local, per-mode calibration for flick casting. Y is stored before viewport scaling."""
from __future__ import annotations

from dataclasses import dataclass, field
import json
import os
from pathlib import Path
from statistics import median
import tempfile
from typing import Literal

from maapetit.paths import app_root

GainPair = tuple[float | None, float | None]


# V1 could save gains inherited from failed casts. Never seed the new filter with them.
_CACHE_VERSION = 2
FLICK_GAIN_MIN = 0.5
FLICK_GAIN_MAX = 40.0


@dataclass
class FlickTrial:
    """One cast's adjusted gains are provisional until the final lock."""

    previous_candidates: dict[int, list[float]]
    values: list[float | None] = field(default_factory=lambda: [None, None])
    confirmed_large: list[bool] = field(default_factory=lambda: [False, False])
    confirmed_large_values: list[float | None] = field(default_factory=lambda: [None, None])
    direct_observed: list[bool] = field(default_factory=lambda: [False, False])
    overshot_axes: list[bool] = field(default_factory=lambda: [False, False])
    corrections: int = 0
    rejected: str = ""
    recovery: bool = False

    def motion(self, *, direct: bool, probing: bool, retry: bool) -> None:
        if not direct:
            self.corrections += 1
        if retry:
            self.rejected = "限幅重试"
        elif probing:
            self.rejected = "微扫探测"
        elif self.corrections > (6 if self.recovery else 3) and not self.rejected:
            self.rejected = "多次纠偏"


class GainHistory:
    """One sample per accepted cast per axis, never one vote per correction."""

    def __init__(self, seed: GainPair = (None, None)) -> None:
        self.samples: list[list[float]] = [[] if value is None else [value] for value in seed]
        self._established: list[bool] = [value is not None for value in seed]
        self._accepted_count: list[int] = [4 if value is not None else 0 for value in seed]
        self._large_shift_streak: list[int] = [0, 0]
        self._large_shift_sign: list[int] = [0, 0]

    def is_established(self, axis: int) -> bool:
        return self._established[axis]

    def reset_axis(self, axis: int, value: float | None) -> None:
        self.samples[axis] = [] if value is None else [value]
        self._established[axis] = value is not None
        self._accepted_count[axis] = 4 if value is not None else 0
        self._large_shift_streak[axis] = 0
        self._large_shift_sign[axis] = 0

    def accept(
        self,
        axis: int,
        value: float,
        current: float,
        *,
        confirmed_large: bool = False,
    ) -> float:
        window = self.samples[axis]
        is_large = confirmed_large and (value > current * 1.35 or value < current * 0.74)
        if is_large:
            sign = 1 if value > current else -1
            if sign == self._large_shift_sign[axis]:
                self._large_shift_streak[axis] += 1
            else:
                self._large_shift_sign[axis] = sign
                self._large_shift_streak[axis] = 1
        else:
            self._large_shift_streak[axis] = 0
            self._large_shift_sign[axis] = 0

        self._accepted_count[axis] += 1
        if not window:
            if is_large:
                limit = current * 0.75
                clamped = round(
                    max(FLICK_GAIN_MIN, min(FLICK_GAIN_MAX, current + max(-limit, min(limit, value - current)))),
                    4,
                )
                window.append(clamped)
                return clamped
            window.append(value)
            return value

        window.append(value)
        del window[:-5]

        # Cold-start establishing phase (unseeded axis with <= 4 total accepted casts):
        # allow a confirmed large shift to relocate quickly (+-35% per cast) and drop stale
        # low seeds so one early near-shore cast cannot pin convergence to +8%/cast for an hour.
        if is_large and not self._established[axis]:
            limit = current * 0.35
            delta = value - current
            result = round(
                max(FLICK_GAIN_MIN, min(FLICK_GAIN_MAX, current + max(-limit, min(limit, delta)))),
                4,
            )
            window[:] = [result]
            if self._accepted_count[axis] >= 4:
                self._established[axis] = True
            return result

        if self._accepted_count[axis] >= 4:
            self._established[axis] = True

        # Established / disk-seeded steady state: once established, never re-enter cold-start
        # even if the window shrinks; require two consecutive same-direction casts confirming
        # a large shift before widening the per-cast cap to +-20%.
        if is_large and self._large_shift_streak[axis] >= 2:
            window[:] = window[-2:]
            limit = current * 0.20
            delta = (median(window) - current) * 0.6
            return round(current + max(-limit, min(limit, delta)), 4)

        # Give established calibration less weight per new observation, and bound
        # even a large consistent shift to 8% of the previous accepted gain.
        weight = 0.25 if len(window) >= 4 else 0.5
        delta = (median(window) - current) * weight
        limit = current * 0.08
        return round(current + max(-limit, min(limit, delta)), 4)


class FlickCalibration:
    def __init__(self, key: tuple[Literal["coastal", "pond"], int, int]):
        from maapetit.agent.runtime_paths import data_directory

        self.key = key
        mode, width, height = key
        self.path = data_directory(app_root()) / "config" / "flick_calibration" / f"{mode}-{width}x{height}.json"
        self._saved: GainPair = (None, None)

    def load(self) -> GainPair | None:
        try:
            data = json.loads(self.path.read_text(encoding="utf-8"))
            if not isinstance(data, dict) or data.get("version") != _CACHE_VERSION:
                return None
            x, y = data["x"], data["y"]
            for value in (x, y):
                if value is not None and (
                    type(value) not in (float, int) or not FLICK_GAIN_MIN <= value <= FLICK_GAIN_MAX
                ):
                    return None
            if x is None and y is None:
                return None
            self._saved = (None if x is None else float(x), None if y is None else float(y))
            return self._saved
        except (OSError, ValueError, KeyError, RecursionError):
            return None

    def save(self, gain: tuple[float, float], observed: tuple[bool, bool]) -> bool:
        # Never promote a default or a previous cancelled cast on an unobserved axis.
        x = gain[0] if observed[0] else self._saved[0]
        y = gain[1] if observed[1] else self._saved[1]
        if (x, y) == self._saved:
            return True
        tmp: Path | None = None
        try:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            with tempfile.NamedTemporaryFile(
                dir=self.path.parent, mode="w", encoding="utf-8", delete=False,
            ) as stream:
                tmp = Path(stream.name)
                json.dump({"version": _CACHE_VERSION, "x": x, "y": y}, stream, allow_nan=False)
            os.replace(tmp, self.path)
            tmp = None
            self._saved = (x, y)
            return True
        except (OSError, ValueError):
            return False
        finally:
            if tmp is not None:
                try:
                    tmp.unlink(missing_ok=True)
                except OSError:
                    pass
