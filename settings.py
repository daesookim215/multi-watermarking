"""Parse the small experiment configuration once at the CLI boundary."""

from enum import StrEnum
from pathlib import Path
from typing import Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field, model_validator
from pydantic_core import PydanticCustomError


class Scenario(StrEnum):
    FAIR_REPEAT = "fair_repeat"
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
    calibration_images: int = Field(default=32, ge=1)
    target_psnr: float = Field(default=42.0, gt=0)
    psnr_tolerance: float = Field(default=0.3, gt=0)
    strength_min: float = Field(default=0.05, gt=0)
    strength_max: float = Field(default=8.0, gt=0)
    search_iterations: int = Field(default=16, ge=1)

    @model_validator(mode="after")
    def ordered_bounds(self) -> "FairSettings":
        if self.strength_max <= self.strength_min:
            raise PydanticCustomError("strength_bounds", "fair.strength_max must exceed strength_min")
        return self


class RepeatSettings(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")
    rounds: int = Field(default=20, ge=1, le=20)
    jpeg_rounds: tuple[int, ...] = (1, 2, 3, 5, 10, 15, 20)
    trustmark_rm: bool = True

    @model_validator(mode="after")
    def valid_jpeg_rounds(self) -> "RepeatSettings":
        if len(set(self.jpeg_rounds)) != len(self.jpeg_rounds) or any(k < 1 or k > 20 for k in self.jpeg_rounds):
            raise PydanticCustomError("jpeg_rounds", "jpeg_rounds must be unique rounds in 1..20")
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
    fair_repeat: RepeatSettings = RepeatSettings()
    output_dir: Path = Path("outputs")

    @model_validator(mode="after")
    def evaluation_is_nonempty(self) -> "Config":
        if self.scenario in (Scenario.FAIR, Scenario.FAIR_REPEAT) and self.n_images <= self.fair.calibration_images:
            raise PydanticCustomError("calibration_split", "fair requires n_images > calibration_images")
        return self


def load_config(path: Path) -> Config:
    with path.open(encoding="utf-8") as handle:
        return Config.model_validate(yaml.safe_load(handle))
