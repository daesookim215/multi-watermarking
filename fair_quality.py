from __future__ import annotations

from dataclasses import dataclass
from math import inf, isfinite, log10
from pathlib import Path
from statistics import fmean
from typing import TYPE_CHECKING

import numpy as np
from PIL import Image

from images import load_image, to_array
from messages import payload
from watermark_types import FairWatermark

if TYPE_CHECKING:
    from settings import Config


@dataclass(frozen=True, slots=True)
class QualityTrial:
    strength: float
    mean_psnr: float | None
    psnr_infinite_n: int

    @property
    def objective(self) -> float:
        return inf if self.mean_psnr is None else self.mean_psnr


@dataclass(frozen=True, slots=True)
class Calibration:
    method: str
    default: QualityTrial
    matched: QualityTrial
    target_psnr: float
    tolerance: float
    target_achieved: bool
    target_in_range: bool
    status: str
    trials: tuple[QualityTrial, ...]


def image_psnr(original: Image.Image, marked: Image.Image) -> float:
    mse = float(np.mean((to_array(original) - to_array(marked)) ** 2))
    return -10 * log10(mse) if mse else inf


@dataclass(frozen=True, slots=True)
class CalibrationSet:
    config: Config
    paths: tuple[Path, ...]

    def measure(self, method: FairWatermark, strength: float) -> QualityTrial:
        qualities = []
        for index, path in enumerate(self.paths):
            image = load_image(path)
            stream = 111 if method.name == "trustmark" else 121
            message = payload(method.payload_length, (self.config.seed, index, stream))
            qualities.append(image_psnr(image, method.embed(image, message, strength)))
        infinite_n = sum(not isfinite(value) for value in qualities)
        return QualityTrial(strength, None if infinite_n else fmean(qualities), infinite_n)

    def calibrate(self, method: FairWatermark) -> Calibration:
        settings = self.config.fair
        default = self.measure(method, method.default_strength)
        low, high = settings.strength_min, settings.strength_max
        trials = [self.measure(method, low), self.measure(method, high)]
        target = settings.target_psnr
        in_range = trials[1].objective <= target <= trials[0].objective
        if low <= default.strength <= high:
            trials.append(default)
        best = min(trials, key=lambda trial: abs(trial.objective - target))
        if in_range:
            for _ in range(settings.search_iterations):
                if abs(best.objective - target) <= settings.psnr_tolerance:
                    break
                mid = (low + high) / 2
                trial = self.measure(method, mid)
                trials.append(trial)
                best = min(trials, key=lambda item: abs(item.objective - target))
                if trial.objective > target:
                    low = mid
                else:
                    high = mid
        achieved = abs(best.objective - target) <= settings.psnr_tolerance
        status = "matched" if achieved else ("tolerance_not_reached" if in_range else "target_out_of_range")
        return Calibration(method.name, default, best, target, settings.psnr_tolerance,
                           achieved, in_range, status, tuple(trials))
