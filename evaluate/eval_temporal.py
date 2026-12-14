"""从缓存轨迹评测篡改区间、逐帧判断、帧间稳定性和身份配对，保存定位明细与汇总指标。"""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np
import torch
from sklearn.metrics import confusion_matrix, f1_score, roc_auc_score

from data.splits import (
    DFD_TEST_ACTORS,
    parse_celebdf_relpath,
    parse_dfd_filename,
)
from evaluate.metrics import (
    bootstrap_ci,
    bootstrap_macro_f1,
    compute_flips_per_min,
    compute_temporal_ap,
    compute_tpr_at_fpr,
)
from src.config import CACHE_ROOT, OUTPUTS_DIR, WEIGHTS
from src.face.arcface import compute_identity_signals
from src.local_detector.bigru import TrackTempoNet
from src.local_detector.calibrator import CalibrationParams, sigmoid_np
from src.local_detector.decoder import decode_hysteresis_intervals
from train.sequences import (
    _load_track_from_npz,
)


@torch.inference_mode()
def _evaluate_l14_benchmarks(
    npz_root: Path,
    model: TrackTempoNet,
    calib: CalibrationParams,
) -> tuple[dict[str, Any], dict[str, dict[str, Any]]]:
    """在同一批缓存轨迹上评估混剪定位和身份配对。"""
    model.eval()
    model_cpu = model.cpu()
    tau_high, tau_low = calib.get_thresholds("balanced_5pct")
    records = json.loads((npz_root / "track_index.json").read_text(encoding="utf-8"))

    # --- 1. Exp 2 Temporal Localization & Flicker / BG-FPR ---
    spliced_test, pure_real_test, bg_passerby_test = [], [], []
    for r in records:
        npz_p = npz_root / r["track_npz"]
        if not npz_p.is_file():
            continue
        with np.load(npz_p, allow_pickle=False) as d:
            tids = [int(x) for x in d["track_ids"]]
        if not tids:
            continue
        if r["dataset"] == "spliced" and r["split"] == "test":
            spliced_test.append(
                {
                    "video_id": r["video_id"],
                    "npz_path": npz_p,
                    "tid": tids[0],
                    "spliced_meta": r["spliced_meta"],
                }
            )
        elif r["dataset"] == "ffpp" and r["split"] == "test":
            if r["method"] == "original":
                pure_real_test.append({"npz_path": npz_p, "tid": tids[0]})
            elif r["method"] != "FaceShifter":
                for tid in tids:
                    trk = _load_track_from_npz(npz_p, tid)
                    if float(trk["is_fg"].mean()) < 0.3 and len(trk["z_cls"]) >= 8:
                        bg_passerby_test.append({"npz_path": npz_p, "tid": tid})

    def _prob_fn(trk: dict[str, np.ndarray]) -> tuple[np.ndarray, np.ndarray]:
        T = len(trk["z_cls"])
        id_f = np.zeros((1, T, 4), dtype=np.float32)
        id_f[0, :, 3] = trk["id_jitter"]
        out = model_cpu(
            torch.from_numpy(trk["z_cls"][None, ...]),
            torch.from_numpy(trk["logits_bin"][None, ...]),
            torch.from_numpy(trk["logits_type"][None, ...]),
            torch.from_numpy(trk["q_t"][None, ...]),
            torch.from_numpy(id_f),
        )
        probs = np.asarray(
            sigmoid_np(out["frame_logits"][0].numpy() / max(calib.temp_fake, 1e-4)), dtype=np.float32
        )
        gates = out["quality_gate"][0].numpy()
        return probs, gates

    gt_map = {
        it["video_id"]: (it["spliced_meta"]["t_start"], it["spliced_meta"]["t_end"])
        for it in spliced_test
    }
    seg_preds, all_yf, all_pf = [], [], []
    per_video_scores: dict[str, dict[str, Any]] = {}

    for it in spliced_test:
        trk = _load_track_from_npz(it["npz_path"], it["tid"])
        ts, fi = trk["timestamps"], trk["frame_indices"]
        probs, _ = _prob_fn(trk)
        meta = it["spliced_meta"]
        yf = ((ts >= meta["t_start"]) & (ts <= meta["t_end"])).astype(np.int32)
        pf = (probs >= tau_high).astype(np.int32)
        all_yf.append(yf)
        all_pf.append(pf)
        ivs = decode_hysteresis_intervals(
            ts, fi, probs, tau_high=tau_high, tau_low=tau_low, min_duration_sec=0.5, merge_gap_sec=0.3
        )
        for iv in ivs:
            seg_preds.append(
                {
                    "video_id": it["video_id"],
                    "t_start": iv.t_start,
                    "t_end": iv.t_end,
                    "score": iv.mean_prob,
                }
            )
        k = max(1, int(np.ceil(0.20 * len(probs))))
        trk_score = float(np.sort(probs)[-k:].mean())
        per_video_scores[it["video_id"]] = {
            "track_fake_prob": round(trk_score, 5),
            "pred_alert": int(trk_score >= tau_high or len(ivs) > 0),
            "intervals": [iv.to_dict() for iv in ivs],
        }

    flips_list, real_fp, real_tot = [], 0, 0
    for it in pure_real_test:
        trk = _load_track_from_npz(it["npz_path"], it["tid"])
        probs, _ = _prob_fn(trk)
        b = (probs >= tau_high).astype(np.int32)
        dur = float(trk["timestamps"][-1] - trk["timestamps"][0]) if len(trk["timestamps"]) > 1 else 1.0
        flips_list.append(compute_flips_per_min(b, max(dur, 0.5)))
        real_fp += int(b.sum())
        real_tot += int(len(b))

    bg_fp, bg_tot = 0, 0
    for it in bg_passerby_test:
        trk = _load_track_from_npz(it["npz_path"], it["tid"])
        probs, _ = _prob_fn(trk)
        b = (probs >= tau_high) & (trk["min_sides"] >= 48.0)
        bg_fp += int(b.sum())
        bg_tot += int(len(probs))

    exp2_l14 = {
        "method": "TrackTempoNet-L/14-BiGRU (Cloud High-Precision)",
        "ap_tiou_0_30": round(compute_temporal_ap(seg_preds, gt_map, 0.30) * 100.0, 2),
        "ap_tiou_0_50": round(compute_temporal_ap(seg_preds, gt_map, 0.50) * 100.0, 2),
        "ap_tiou_0_75": round(compute_temporal_ap(seg_preds, gt_map, 0.75) * 100.0, 2),
        "frame_f1": round(
            float(f1_score(np.concatenate(all_yf), np.concatenate(all_pf), zero_division=0)) * 100.0, 2
        ),
        "real_flips_per_min": round(float(np.mean(flips_list)), 2),
        "real_frame_fpr": round(100.0 * real_fp / max(real_tot, 1), 2),
        "bg_fpr": round(100.0 * bg_fp / max(bg_tot, 1), 2),
    }

    # --- 2. Exp 3 4-Quadrant on DFD Test-10 & Celeb-DF-v2 Cross-Interview ---
    dfd_items, dfd_refs = [], defaultdict(list)
    celeb_test, celeb_refs = [], defaultdict(list)
    for r in records:
        npz_p = npz_root / r["track_npz"]
        if not npz_p.is_file():
            continue
        with np.load(npz_p, allow_pickle=False) as d:
            tids = [int(x) for x in d["track_ids"]]
        if not tids:
            continue
        if r["dataset"] == "dfd" and r["split"] == "test":
            info = parse_dfd_filename(r["clip"])
            if info["target_portrait_actor"] not in DFD_TEST_ACTORS:
                continue
            it = {
                "npz_path": npz_p,
                "tid": tids[0],
                "clip": r["clip"],
                "is_fake": bool(info["is_fake"]),
                "target_actor": info["target_portrait_actor"],
                "scene": info["scene"],
            }
            dfd_items.append(it)
            if not info["is_fake"]:
                dfd_refs[info["target_portrait_actor"]].append(it)
        elif r["dataset"] == "celebdf":
            info = parse_celebdf_relpath(r["clip"])
            it = {
                "npz_path": npz_p,
                "tid": tids[0],
                "clip": r["clip"],
                "is_fake": bool(r["celeb_label"] == 1),
                "target_actor": info["target_portrait_actor"],
                "interview_id": info["interview_id"],
            }
            if r["split"] == "test518":
                celeb_test.append(it)
            if not it["is_fake"] and info["folder"] == "Celeb-real":
                celeb_refs[info["target_portrait_actor"]].append(it)

    def _eval_4q(items: list[dict], refs: dict[str, list[dict]], scene_key: str) -> dict[str, Any]:
        actors = sorted(refs.keys())
        gt_q, pred_q, yt_a, ys_a, nr_t, nr_s = [], [], [], [], [], []
        for idx, it in enumerate(items):
            ta, q_sc = it["target_actor"], it[scene_key]
            pair_specs = []
            same_cands = [rf for rf in refs.get(ta, []) if rf[scene_key] != q_sc]
            if same_cands:
                pair_specs.append((same_cands[0], 1 if it["is_fake"] else 0))
            other_actors = [a for a in actors if a != ta]
            if other_actors:
                oa = other_actors[idx % len(other_actors)]
                pair_specs.append((refs[oa][0], 3 if it["is_fake"] else 2))
            for rf, gq in pair_specs:
                q_trk = _load_track_from_npz(it["npz_path"], it["tid"])
                r_trk = _load_track_from_npz(rf["npz_path"], rf["tid"])
                e_seq = q_trk.get(
                    "e_t", np.repeat(q_trk["e_mean"][None, :], len(q_trk["z_cls"]), axis=0)
                )
                id_feats = compute_identity_signals(e_seq, r_trk["e_mean"][None, :])
                out = model_cpu(
                    torch.from_numpy(q_trk["z_cls"][None, ...]),
                    torch.from_numpy(q_trk["logits_bin"][None, ...]),
                    torch.from_numpy(q_trk["logits_type"][None, ...]),
                    torch.from_numpy(q_trk["q_t"][None, ...]),
                    torch.from_numpy(id_feats[None, ...]),
                )
                cal_p = np.asarray(
                    sigmoid_np(out["frame_logits"][0].numpy() / max(calib.temp_fake, 1e-4)),
                    dtype=np.float32,
                )
                k = max(1, int(np.ceil(0.20 * len(cal_p))))
                fp = float(np.sort(cal_p)[-k:].mean())
                ip = float(sigmoid_np(float(out["id_match_logit"][0].item()) / max(calib.temp_id, 1e-4)))

                out_nr = model_cpu(
                    torch.from_numpy(q_trk["z_cls"][None, ...]),
                    torch.from_numpy(q_trk["logits_bin"][None, ...]),
                    torch.from_numpy(q_trk["logits_type"][None, ...]),
                    torch.from_numpy(q_trk["q_t"][None, ...]),
                    torch.from_numpy(id_feats[None, ...]),
                    force_ref_drop=True,
                )
                nr_p = np.asarray(
                    sigmoid_np(out_nr["frame_logits"][0].numpy() / max(calib.temp_fake, 1e-4)),
                    dtype=np.float32,
                )
                nr_t.append(int(it["is_fake"]))
                nr_s.append(float(np.sort(nr_p)[-k:].mean()))

                t_flag, f_flag = (ip >= calib.tau_id_match), (fp >= tau_high)
                pq = (1 if f_flag else 0) if t_flag else (3 if f_flag else 2)
                gt_q.append(gq)
                pred_q.append(pq)
                yt_a.append(int(gq == 1))
                ys_a.append(ip * fp)

        yt_q_arr = np.asarray(gt_q, dtype=np.int32)
        yp_q_arr = np.asarray(pred_q, dtype=np.int32)
        yt_a_arr = np.asarray(yt_a, dtype=np.int32)
        ys_a_arr = np.asarray(ys_a, dtype=np.float64)
        return {
            "n_pairs": len(gt_q),
            "macro_f1": bootstrap_macro_f1(yt_q_arr, yp_q_arr, n_boot=1000, seed=42),
            "q2_alert_auroc": bootstrap_ci(yt_a_arr, ys_a_arr, roc_auc_score, n_boot=1000, seed=42),
            "tpr_at_fpr_5pct": bootstrap_ci(
                yt_a_arr, ys_a_arr, lambda t, s: compute_tpr_at_fpr(t, s, 0.05), n_boot=1000, seed=42
            ),
            "tpr_at_fpr_1pct": bootstrap_ci(
                yt_a_arr, ys_a_arr, lambda t, s: compute_tpr_at_fpr(t, s, 0.01), n_boot=1000, seed=42
            ),
            "general_mode_has_ref_0_auroc": round(float(roc_auc_score(nr_t, nr_s)), 5),
            "confusion_matrix": confusion_matrix(yt_q_arr, yp_q_arr, labels=[0, 1, 2, 3]).tolist(),
        }

    exp3_l14 = {
        "dfd_test10": _eval_4q(dfd_items, dfd_refs, "scene"),
        "celebdf_cross_interview": _eval_4q(celeb_test, celeb_refs, "interview_id"),
    }
    return {"localization": exp2_l14, "identity": exp3_l14}, per_video_scores


def main():
    """读取时序模型、校准参数和轨迹缓存，分别保存汇总指标与逐视频定位结果。"""
    parser = argparse.ArgumentParser()
    parser.add_argument("--weights", type=Path, default=WEIGHTS)
    root = parser.parse_args().weights
    model, _ = TrackTempoNet.load_checkpoint(root / "track_tempo_l14_bigru.pt")
    calib = CalibrationParams.load(root / "calibration_params_l14.json")
    result, scores = _evaluate_l14_benchmarks(CACHE_ROOT / "npz", model, calib)
    OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)
    for name, rows in [("temporal", result), ("scores", scores)]:
        (OUTPUTS_DIR / (name + ".json")).write_text(json.dumps(rows, indent=2), encoding="utf8")


if __name__ == "__main__":
    main()
