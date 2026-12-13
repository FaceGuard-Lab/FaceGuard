"""Dual-threshold forgery interval extraction [t_start, t_end] & five-state business matrix decision."""

from __future__ import annotations

from typing import Optional

import numpy as np

from ..schemas import (
    BusinessState,
    ForgerySubtype,
    OperatingMode,
    TemporalInterval,
    TrackletDecision,
    TrackletFeatures,
)
from .calibrator import (
    CalibrationParams,
    sigmoid_np,
    softmax_binary_fake_prob,
    top_k_mean_prob,
)


def decode_hysteresis_intervals(
    timestamps_sec: np.ndarray,
    frame_indices: np.ndarray,
    probs: np.ndarray,
    tau_high: float,
    tau_low: float,
    min_duration_sec: float = 0.50,
    merge_gap_sec: float = 0.30,
    valid_mask: Optional[np.ndarray] = None,
    subtype: ForgerySubtype = "IDENTITY_SWAP",
) -> list[TemporalInterval]:
    """Extract contiguous forgery intervals [t_start, t_end] using high/low dual thresholds.

    A segment starts when prob >= tau_high and stays active while prob >= tau_low (avoiding
    fragmentation from score jitter near a single cutoff). Nearby segments separated by
    <= merge_gap_sec are merged, and segments shorter than min_duration_sec are filtered out.
    """
    ts = np.asarray(timestamps_sec, dtype=np.float64)
    fi = np.asarray(frame_indices, dtype=np.int32)
    p = np.asarray(probs, dtype=np.float64)
    T = len(ts)
    if T == 0:
        return []

    if valid_mask is None:
        valid = np.ones((T,), dtype=bool)
    else:
        valid = np.asarray(valid_mask, dtype=bool)

    active = np.zeros((T,), dtype=bool)
    in_seg = False
    for i in range(T):
        if not valid[i]:
            # Keep current state through brief masked dips if above tau_low
            if in_seg and p[i] < tau_low:
                in_seg = False
            active[i] = in_seg
            continue
        if not in_seg:
            if p[i] >= tau_high:
                in_seg = True
        else:
            if p[i] < tau_low:
                in_seg = False
        active[i] = in_seg

    # Extract raw [start_idx, end_idx] spans
    raw_spans: list[tuple[int, int]] = []
    i = 0
    while i < T:
        if active[i]:
            j = i
            while j + 1 < T and active[j + 1]:
                j += 1
            raw_spans.append((i, j))
            i = j + 1
        else:
            i += 1

    if not raw_spans:
        return []

    # Merge spans separated by <= merge_gap_sec
    merged: list[tuple[int, int]] = [raw_spans[0]]
    for s, e in raw_spans[1:]:
        prev_s, prev_e = merged[-1]
        if ts[s] - ts[prev_e] <= merge_gap_sec:
            merged[-1] = (prev_s, e)
        else:
            merged.append((s, e))

    # Estimate frame step for single-sample duration lower bound
    dt = float(np.median(np.diff(ts))) if T > 1 else 0.1
    intervals: list[TemporalInterval] = []
    for s, e in merged:
        # Must actually have reached tau_high at least once inside span
        if float(p[s : e + 1].max()) < tau_high:
            continue
        t_start = float(ts[s])
        t_end = float(ts[e])
        dur = max(t_end - t_start, dt)
        if dur < min_duration_sec and (e - s + 1) < 2:
            continue
        if (t_end - t_start) < min_duration_sec and T > 1:
            # Allow if covered span + half step >= min_duration_sec, otherwise discard short spike
            if (t_end - t_start + 0.5 * dt) < min_duration_sec:
                continue
        seg_p = p[s : e + 1]
        rel_peak = int(np.argmax(seg_p))
        peak_idx = s + rel_peak
        intervals.append(
            TemporalInterval(
                t_start=t_start,
                t_end=t_end,
                duration=t_end - t_start,
                peak_time=float(ts[peak_idx]),
                peak_prob=float(seg_p[rel_peak]),
                mean_prob=float(seg_p.mean()),
                start_frame=int(fi[s]),
                end_frame=int(fi[e]),
                subtype=subtype,
            )
        )
    return intervals


def classify_tracklet_decision(
    track: TrackletFeatures,
    frame_logits: np.ndarray,
    id_match_logit: float,
    type_logits: np.ndarray,
    quality_gate: np.ndarray,
    id_cos_mean: float,
    id_cos_max: float,
    has_ref: bool,
    calib: CalibrationParams,
    operating_mode: OperatingMode = "balanced_5pct",
    raw_frame_probs: Optional[np.ndarray] = None,
) -> TrackletDecision:
    """Apply Stage-4 calibration, abstain guard, dual-threshold interval extraction, and 5-state mapping."""
    tau_high, tau_low = calib.get_thresholds(operating_mode)
    cal_probs = np.asarray(sigmoid_np(frame_logits / max(calib.temp_fake, 1e-4)), dtype=np.float32)

    if raw_frame_probs is None:
        raw_p = softmax_binary_fake_prob(track.logits_bin)
    else:
        raw_p = np.asarray(raw_frame_probs, dtype=np.float32)

    abstain_mask = (track.min_sides_px < calib.min_side_px) | (quality_gate < calib.tau_quality_gate)
    abstain_ratio = float(abstain_mask.mean()) if len(abstain_mask) > 0 else 1.0
    valid_mask = ~abstain_mask

    # Subtype prediction from 3-class head: 0=REAL, 1=IDENTITY_SWAP, 2=REENACTMENT
    t_logits = np.asarray(type_logits, dtype=np.float64).ravel()
    swap_vs_reenact = "IDENTITY_SWAP" if t_logits[1] >= t_logits[2] else "REENACTMENT"

    intervals = decode_hysteresis_intervals(
        timestamps_sec=track.timestamps_sec,
        frame_indices=track.frame_indices,
        probs=cal_probs,
        tau_high=tau_high,
        tau_low=tau_low,
        min_duration_sec=calib.min_duration_sec,
        merge_gap_sec=calib.merge_gap_sec,
        valid_mask=valid_mask,
        subtype=swap_vs_reenact,
    )

    # Track-level forgery probability: top-20% mean on valid frames (or max localized interval mean)
    pool_probs = cal_probs[valid_mask] if valid_mask.any() else cal_probs
    track_fake_prob = top_k_mean_prob(pool_probs, top_ratio=0.20)
    if intervals:
        track_fake_prob = max(track_fake_prob, max(float(iv.mean_prob) for iv in intervals))
    is_fake = (len(intervals) > 0) or (track_fake_prob >= tau_high and valid_mask.any())

    # Supervised calibrated identity match probability (never hardcoded 0.6)
    id_match_prob = (
        float(sigmoid_np(float(id_match_logit) / max(calib.temp_id, 1e-4))) if has_ref else 0.0
    )
    is_target = bool(has_ref and id_match_prob >= calib.tau_id_match)

    # Peak frame (for key evidence frame heatmap)
    if len(cal_probs) > 0:
        if valid_mask.any():
            masked_p = np.where(valid_mask, cal_probs, -1.0)
            peak_rel = int(np.argmax(masked_p))
        else:
            peak_rel = int(np.argmax(cal_probs))
        peak_frame_idx = int(track.frame_indices[peak_rel])
        peak_time_sec = float(track.timestamps_sec[peak_rel])
        peak_prob = float(cal_probs[peak_rel])
    else:
        peak_frame_idx, peak_time_sec, peak_prob = 0, 0.0, 0.0

    # Five-state business matrix assignment
    if abstain_ratio >= calib.abstain_track_ratio:
        if track_fake_prob >= tau_high:
            state = BusinessState.LOW_QUALITY_REVIEW
        else:
            state = BusinessState.LOW_QUALITY_SKIP
    elif not has_ref:
        state = BusinessState.TARGET_FORGERY_ALERT if is_fake else BusinessState.TARGET_REAL
    else:
        if is_target and not is_fake:
            state = BusinessState.TARGET_REAL
        elif is_target and is_fake:
            state = BusinessState.TARGET_FORGERY_ALERT
        elif (not is_target) and (not is_fake):
            state = BusinessState.UNRELATED_REAL
        else:
            state = BusinessState.NON_TARGET_FORGERY

    subtype: ForgerySubtype = swap_vs_reenact if is_fake else "REAL"

    return TrackletDecision(
        track_id=track.track_id,
        state=state,
        has_ref=has_ref,
        id_match_prob=id_match_prob,
        id_cosine_mean=float(id_cos_mean),
        id_cosine_max=float(id_cos_max),
        track_fake_prob=track_fake_prob,
        forgery_subtype=subtype,
        frame_indices=track.frame_indices,
        timestamps_sec=track.timestamps_sec,
        bboxes_xywh=track.bboxes_xywh,
        frame_probs=cal_probs,
        raw_frame_probs=raw_p,
        quality_gate=quality_gate,
        abstain_mask=abstain_mask,
        abstain_ratio=abstain_ratio,
        intervals=intervals,
        peak_frame_idx=peak_frame_idx,
        peak_time_sec=peak_time_sec,
        peak_prob=peak_prob,
    )
