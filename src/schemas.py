"""人脸轨迹、时间区间与判定结果。"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Literal, Optional

import numpy as np


class BusinessState(str, Enum):
    """轨迹状态，其中低清样本分为跳过和人工复核。"""

    TARGET_REAL = "TARGET_REAL"
    TARGET_FORGERY_ALERT = "TARGET_FORGERY_ALERT"
    UNRELATED_REAL = "UNRELATED_REAL"
    NON_TARGET_FORGERY = "NON_TARGET_FORGERY"
    LOW_QUALITY_SKIP = "LOW_QUALITY_SKIP"
    LOW_QUALITY_REVIEW = "LOW_QUALITY_REVIEW"


ForgerySubtype = Literal["REAL", "IDENTITY_SWAP", "REENACTMENT", "UNKNOWN"]
OperatingMode = Literal["strict_1pct", "balanced_5pct"]


@dataclass
class TrackletFeatures:
    """Tracklet-level packed temporal features across T sampled frames."""

    track_id: int
    video_id: str
    fps: float
    total_video_frames: int
    frame_indices: np.ndarray
    timestamps_sec: np.ndarray
    bboxes_xywh: np.ndarray
    min_sides_px: np.ndarray
    q_t: np.ndarray
    z_cls: np.ndarray
    logits_bin: np.ndarray
    logits_type: np.ndarray
    id_jitter: np.ndarray
    e_t: Optional[np.ndarray] = None
    e_mean: Optional[np.ndarray] = None
    det_scores: Optional[np.ndarray] = None
    landmarks: Optional[np.ndarray] = None


@dataclass
class TemporalInterval:
    """Decoded contiguous suspicious forgery interval [t_start, t_end]."""

    t_start: float
    t_end: float
    duration: float
    peak_time: float
    peak_prob: float
    mean_prob: float
    start_frame: int
    end_frame: int
    subtype: ForgerySubtype = "IDENTITY_SWAP"

    def to_dict(self) -> dict[str, Any]:
        return {
            "t_start": round(float(self.t_start), 3),
            "t_end": round(float(self.t_end), 3),
            "duration": round(float(self.duration), 3),
            "peak_time": round(float(self.peak_time), 3),
            "peak_prob": round(float(self.peak_prob), 4),
            "mean_prob": round(float(self.mean_prob), 4),
            "start_frame": int(self.start_frame),
            "end_frame": int(self.end_frame),
            "subtype": self.subtype,
        }


@dataclass
class TrackletDecision:
    """Final Stage-4 calibrated decision for a single face tracklet."""

    track_id: int
    state: BusinessState
    has_ref: bool
    id_match_prob: float
    id_cosine_mean: float
    id_cosine_max: float
    track_fake_prob: float
    forgery_subtype: ForgerySubtype
    frame_indices: np.ndarray
    timestamps_sec: np.ndarray
    bboxes_xywh: np.ndarray
    frame_probs: np.ndarray
    raw_frame_probs: np.ndarray
    quality_gate: np.ndarray
    abstain_mask: np.ndarray
    abstain_ratio: float
    intervals: list[TemporalInterval] = field(default_factory=list)
    peak_frame_idx: int = 0
    peak_time_sec: float = 0.0
    peak_prob: float = 0.0
    matched_identity: Optional[str] = None

    def to_summary_dict(self) -> dict[str, Any]:
        return {
            "track_id": int(self.track_id),
            "state": self.state.value,
            "has_ref": bool(self.has_ref),
            "id_match_prob": round(float(self.id_match_prob), 4),
            "id_cosine_mean": round(float(self.id_cosine_mean), 4),
            "id_cosine_max": round(float(self.id_cosine_max), 4),
            "track_fake_prob": round(float(self.track_fake_prob), 4),
            "forgery_subtype": self.forgery_subtype,
            "abstain_ratio": round(float(self.abstain_ratio), 4),
            "peak_frame_idx": int(self.peak_frame_idx),
            "peak_time_sec": round(float(self.peak_time_sec), 3),
            "peak_prob": round(float(self.peak_prob), 4),
            "intervals": [iv.to_dict() for iv in self.intervals],
            "matched_identity": self.matched_identity,
        }
