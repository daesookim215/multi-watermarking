"""Parse the small experiment configuration once at the CLI boundary."""

from enum import StrEnum
from pathlib import Path
from typing import Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field, model_validator
from pydantic_core import PydanticCustomError


class Scenario(StrEnum):
    FAIR = "fair"
    BASELINE = "baseline"
    OVERWRITE = "overwrite_same"
    CROSS = "cross_method"
    COPY = "copy_attack"


class DetectionMode(StrEnum):
    VERIFY = "message_verification"
    SCORE = "score_only"


class TrustMarkSettings(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")
    model_variant: Literal["Q"] = "Q"
    encoding: Literal["BCH_5"] = "BCH_5"
    strength: float = Field(default=1.0, ge=1.0, le=1.0)


class VideoSealSettings(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")
    model: Literal["videoseal"] = "videoseal"
    detection: DetectionMode = DetectionMode.VERIFY
    verification_p_threshold: float = Field(default=1e-6, gt=0, lt=1)


class FairSettings(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")
    quality_points: tuple[Literal["default", "psnr_matched"], ...] = Field(
        default=("default", "psnr_matched"), min_length=1, max_length=2,
    )
    calibration_images: int = Field(default=32, ge=1)
    target_psnr: float = Field(default=42.0, gt=0)
    psnr_tolerance: float = Field(default=0.3, gt=0)
    strength_min: float = Field(default=0.05, gt=0)
    strength_max: float = Field(default=8.0, gt=0)
    search_iterations: int = Field(default=16, ge=1)

    @model_validator(mode="after")
    def ordered_bounds(self) -> "FairSettings":
        if len(set(self.quality_points)) != len(self.quality_points):
            raise PydanticCustomError("quality_points", "fair.quality_points must be unique")
        if self.strength_max <= self.strength_min:
            raise PydanticCustomError("strength_bounds", "fair.strength_max must exceed strength_min")
        return self


class Config(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")
    scenario: Scenario
    n_images: int = Field(default=200, ge=3)
    image_dir: Path
    seed: int = Field(default=0, ge=0)
    trustmark: TrustMarkSettings = TrustMarkSettings()
    videoseal: VideoSealSettings = VideoSealSettings()
    fair: FairSettings = FairSettings()
    output_dir: Path = Path("outputs")

    @model_validator(mode="after")
    def evaluation_is_nonempty(self) -> "Config":
        if self.scenario is Scenario.FAIR and self.n_images <= self.fair.calibration_images:
            raise PydanticCustomError("calibration_split", "fair requires n_images > calibration_images")
        return self


def load_config(path: Path) -> Config:
    with path.open(encoding="utf-8") as handle:
        return Config.model_validate(yaml.safe_load(handle))
