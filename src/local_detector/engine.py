"""按轨迹组织人脸特征。视觉网络分批推理，BiGRU 在 CPU 上处理整条轨迹。"""

from pathlib import Path
from typing import Any, Optional

import cv2
import numpy as np
import torch
from PIL import Image

from src.config import CLIP_PATH, WEIGHTS
from src.face.align import align_face_dual
from src.face.arcface import ArcFaceEmbedder, compute_identity_signals, l2_normalize
from src.face.detector import YuNetDetector
from src.face.quality import compute_quality_6d
from src.face.reference import align_face_112
from src.face.tracker import FaceTracker
from src.schemas import OperatingMode, TrackletDecision, TrackletFeatures

from .bigru import TrackTempoNet
from .calibrator import CalibrationParams
from .decoder import classify_tracklet_decision
from .features import _infer_gend_crops
from .gend import GenDCLIP


class LocalDetector:
    """管理人脸分支模型，将视频拆分为人物轨迹并逐条判定。"""
    def __init__(self, device="cpu", weights=WEIGHTS):
        self.device = device
        self.yunet = YuNetDetector()
        self.arcface = ArcFaceEmbedder()
        self.gend = GenDCLIP(str(CLIP_PATH))
        self.gend.load_delta_checkpoint(weights / "gend_l14_sym_delta.pt")
        self.gend.to(device).eval()
        self.tempo, _ = TrackTempoNet.load_checkpoint(weights / "track_tempo_l14_bigru.pt")
        self.tempo.eval()
        if self.tempo.z_dim != self.gend.hidden_size or self.tempo.z_dim != 1024:
            raise ValueError("L/14 的视觉特征应为 1024 维")
        self.calib = CalibrationParams.load(weights / "calibration_params_l14.json")

    def references(self, paths):
        if not paths:
            return None
        crops = []
        for p in paths:
            with Image.open(p) as im:
                rgb = im.convert("RGB")
            faces = self.yunet.detect(cv2.cvtColor(np.asarray(rgb), cv2.COLOR_RGB2BGR))
            if len(faces) != 1:
                raise ValueError(f"每张参考照应当只有一张可检测的人脸: {p}")
            crops.append(np.asarray(align_face_112(rgb, faces[0]["landmarks_5x2"])))
        return self.arcface.embed_crops(crops)

    @torch.inference_mode()
    def extract_tracks_from_video(
        self,
        video_path: Path | str,
        target_fps: float = 8.0,
        max_frames_sampled: int = 240,
    ) -> tuple[list[TrackletFeatures], dict[str, Any]]:
        """Decode video at smart target_fps, detect, align, embed, track, and extract CLIP features."""
        vpath = Path(video_path)
        cap = cv2.VideoCapture(str(vpath))
        if not cap.isOpened():
            raise IOError(f"Cannot open video: {vpath}")
        fps = float(cap.get(cv2.CAP_PROP_FPS) or 30.0)
        declared = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        fw = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        fh = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

        step = max(int(round(fps / max(target_fps, 1.0))), 1)
        if declared > 0 and (declared // step) > max_frames_sampled:
            sample_set = set(np.linspace(0, declared - 1, max_frames_sampled, dtype=int).tolist())
        else:
            sample_set = None

        tracker = FaceTracker(fps=fps, max_age_sec=1.5)

        fidx = 0
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            do_sample = (fidx in sample_set) if sample_set is not None else (fidx % step == 0)
            if do_sample:
                faces = self.yunet.detect(frame)
                if faces:
                    crops_112, enriched = [], []
                    for f in faces:
                        al = align_face_dual(frame, f["landmarks_5x2"], return_112=True, return_224=True)
                        q6 = compute_quality_6d(
                            f["bbox_xywh"],
                            (fw, fh),
                            f["det_score"],
                            al["crop_112_rgb"],
                            f["landmarks_5x2"],
                            al["lstsq_residual"],
                        )
                        crops_112.append(al["crop_112_rgb"])
                        enriched.append(
                            {
                                **f,
                                "quality_6d": q6,
                                "crop_224_rgb": al["crop_224_rgb"],
                            }
                        )
                    embs = self.arcface.embed_crops(crops_112, batch_size=32)
                    tracker.step(fidx, fidx / max(fps, 1.0), enriched, embs)
            fidx += 1
        cap.release()

        raw_tracks = tracker.finalize(min_length=2)
        tracklets: list[TrackletFeatures] = []

        for trk in raw_tracks:
            z_cls, logits_bin, logits_type = _infer_gend_crops(
                self.gend, np.stack(trk.crops_224), self.device, batch_size=16
            )
            e_seq = np.stack(trk.embeddings, axis=0).astype(np.float32)
            id_sig = compute_identity_signals(e_seq, None)
            e_mean = l2_normalize(e_seq.mean(axis=0, keepdims=True), axis=-1)[0]

            tf = TrackletFeatures(
                track_id=trk.track_id,
                video_id=vpath.stem,
                fps=fps,
                total_video_frames=fidx,
                frame_indices=np.asarray(trk.frame_indices, dtype=np.int32),
                timestamps_sec=np.asarray(trk.timestamps, dtype=np.float32),
                bboxes_xywh=np.stack(trk.bboxes).astype(np.float32),
                min_sides_px=np.asarray(trk.min_sides, dtype=np.float32),
                q_t=np.stack(trk.q_t_list).astype(np.float32),
                z_cls=z_cls,
                logits_bin=logits_bin,
                logits_type=logits_type,
                id_jitter=id_sig[:, 3],
                e_t=e_seq,
                e_mean=e_mean,
                det_scores=np.asarray(trk.det_scores, dtype=np.float32),
            )
            tracklets.append(tf)

        meta = {"fps": fps, "total_frames": fidx, "width": fw, "height": fh}
        return tracklets, meta

    @torch.inference_mode()
    def decide_on_tracklets(
        self,
        tracklets: list[TrackletFeatures],
        ref_bank: Optional[np.ndarray],
        operating_mode: OperatingMode = "balanced_5pct",
    ) -> list[TrackletDecision]:
        has_ref = bool(ref_bank is not None and len(ref_bank) > 0)
        decisions: list[TrackletDecision] = []
        for trk in tracklets:
            e_seq = (
                trk.e_t
                if trk.e_t is not None
                else np.repeat(trk.e_mean[None, :], len(trk.z_cls), axis=0)
            )
            id_feats = compute_identity_signals(e_seq, ref_bank if has_ref else None)
            out = self.tempo(
                torch.from_numpy(trk.z_cls[None, ...].astype(np.float32)),
                torch.from_numpy(trk.logits_bin[None, ...].astype(np.float32)),
                torch.from_numpy(trk.logits_type[None, ...].astype(np.float32)),
                torch.from_numpy(trk.q_t[None, ...].astype(np.float32)),
                torch.from_numpy(id_feats[None, ...].astype(np.float32)),
                force_ref_drop=not has_ref,
            )
            fl = out["frame_logits"][0].numpy()
            id_logit = float(out["id_match_logit"][0].item())
            t_logits = out["type_logits"][0].numpy()
            q_gate = out["quality_gate"][0].numpy()
            dec = classify_tracklet_decision(
                track=trk,
                frame_logits=fl,
                id_match_logit=id_logit,
                type_logits=t_logits,
                quality_gate=q_gate,
                id_cos_mean=float(id_feats[:, 0].mean()) if has_ref else 0.0,
                id_cos_max=float(id_feats[:, 1].max()) if has_ref else 0.0,
                has_ref=has_ref,
                calib=self.calib,
                operating_mode=operating_mode,
            )
            decisions.append(dec)
        return decisions
