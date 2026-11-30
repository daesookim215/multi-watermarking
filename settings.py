"""Parse the small experiment configuration once at the CLI boundary."""

from enum import StrEnum
from pathlib import Path
from typing import Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field, model_validator
from pydantic_core import PydanticCustomError


class Scenario(StrEnum):
    FAIR_POLICY = "fair_policy"
    FAIR_FIVE_CYCLE = "fair_five_cycle"
    FAIR_CROSS_REPEAT = "fair_cross_repeat"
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
    trustmark_rm: bool = True


class CrossRepeatSettings(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")
    rounds: int = Field(default=20, ge=1, le=20)


class FiveCycleSettings(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")
    cycle_images: int = Field(default=60, ge=5, multiple_of=5)
    pair_images: int = Field(default=100, ge=1)


class PolicySettings(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")
    images: int = Field(default=250, ge=3)
    hops: int = Field(default=10, ge=1, le=20)
    depth_cap: int = Field(default=3, ge=1, le=5)
    hop_jpeg_quality: int = Field(default=85, ge=1, le=100)
    conditions: tuple[Literal["clean", "jpeg85", "platform"], ...] = ("clean", "jpeg85")
    platform_resize: float = Field(default=0.75, gt=0, le=1)
    # Per-hop conditions whose final image also goes through the minor-modification set.
    distortion_conditions: tuple[Literal["clean", "jpeg85", "platform"], ...] = ()
    # Sign a real C2PA manifest every hop and recover chains through soft bindings at the last hop.
    c2pa: bool = False
    # Schemes the parties choose from (E6: only C2PA soft-binding registered schemes).
    methods: tuple[Literal["trustmark", "videoseal", "hidden", "mbrs", "dwt_dct_svd", "invismark"], ...] = (
        "trustmark", "videoseal", "hidden", "mbrs", "dwt_dct_svd")
    # E8: known-message FPR on images after the policy images; fpr_only skips the policy stage.
    fpr_images: int = Field(default=0, ge=0)
    fpr_references: int = Field(default=20, ge=1, le=100)
    fpr_only: bool = False
    # E9: same/cross re-embedding robustness and blind repository lookup on the policy images.
    reembed: bool = False
    reembed_only: bool = False
    reembed_rounds: int = Field(default=10, ge=2, le=50)
    reembed_checkpoints: tuple[int, ...] = (2, 5, 10)
    lookup_index_sizes: tuple[int, ...] = (1000, 10000, 100000, 1000000)

    @model_validator(mode="after")
    def distortions_on_run_conditions(self) -> "PolicySettings":
        if not self.conditions or not set(self.distortion_conditions) <= set(self.conditions):
            raise PydanticCustomError("policy_conditions", "distortion_conditions must be a subset of non-empty conditions")
        if len(self.methods) < 2 or len(set(self.methods)) != len(self.methods):
            raise PydanticCustomError("policy_methods", "methods must list at least two distinct schemes")
        if self.images % len(self.methods):
            raise PydanticCustomError("policy_images", "images must be a multiple of len(methods) (balanced 'same' rotation)")
        return self


class InvisMarkSettings(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")
    # Official microsoft/InvisMark checkout (commit 8d5ce55) and its paper checkpoint on the GPU host.
    repo: Path = Path("/root/project/InvisMark")
    checkpoint: Path = Path("/root/project/InvisMark/paper.ckpt")


POLICY_METHODS = ("trustmark", "videoseal", "hidden", "mbrs", "dwt_dct_svd", "invismark")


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
    fair_cross_repeat: CrossRepeatSettings = CrossRepeatSettings()
    fair_five_cycle: FiveCycleSettings = FiveCycleSettings()
    fair_policy: PolicySettings = PolicySettings()
    invismark: InvisMarkSettings = InvisMarkSettings()
    output_dir: Path = Path("outputs")

    @model_validator(mode="after")
    def evaluation_is_nonempty(self) -> "Config":
        if self.scenario is Scenario.FAIR_POLICY:
            needed = self.fair.calibration_images + self.fair_policy.images + self.fair_policy.fpr_images
            if self.n_images < needed:
                raise PydanticCustomError("policy_split", f"fair_policy requires n_images >= {needed}")
        if self.scenario is Scenario.FAIR_FIVE_CYCLE:
            needed = self.fair.calibration_images + max(
                self.fair_five_cycle.cycle_images, self.fair_five_cycle.pair_images)
            if self.n_images < needed:
                raise PydanticCustomError("five_split", f"fair_five_cycle requires n_images >= {needed}")
        if self.scenario in (Scenario.FAIR, Scenario.FAIR_REPEAT, Scenario.FAIR_CROSS_REPEAT) and self.n_images <= self.fair.calibration_images:
            raise PydanticCustomError("calibration_split", "fair requires n_images > calibration_images")
        return self


def load_config(path: Path) -> Config:
    with path.open(encoding="utf-8") as handle:
        return Config.model_validate(yaml.safe_load(handle))
