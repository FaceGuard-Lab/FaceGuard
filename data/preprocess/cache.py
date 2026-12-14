"""读取裁脸和跟踪数据，用选定的 GenD 权重重算视觉特征，按轨迹保存数组和索引。"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from src.config import CACHE_ROOT, CLIP_PATH, WEIGHTS
from src.local_detector.features import _infer_gend_crops
from src.local_detector.gend import GenDCLIP


def main():
    """读取提取清单，过滤长度不足三帧的轨迹，将特征文件的位置写入 track_index.json。"""
    cli = argparse.ArgumentParser()
    cli.add_argument("--weights", type=Path, default=WEIGHTS)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = GenDCLIP(str(CLIP_PATH))
    model.load_delta_checkpoint(cli.parse_args().weights / "gend_l14_sym_delta.pt")
    model.to(device).eval()
    manifest = json.loads((CACHE_ROOT / "extract_manifest.json").read_text(encoding="utf8"))
    root = CACHE_ROOT / "npz"
    root.mkdir(parents=True, exist_ok=True)
    records = []
    for m in manifest:
        raw_p = Path(m["out_npz"])
        rel_out = Path(m["dataset"]) / m["split"] / (raw_p.stem + ".npz")
        dst_p = root / rel_out
        sidecar_p = raw_p.with_suffix(".track.npz")
        if not sidecar_p.is_file():
            continue

        with np.load(raw_p, allow_pickle=False) as d:
            fi = d["frame_indices"]
            if len(fi) == 0:
                continue
            fps = float(d["fps"])
            total_frames = int(d["total_frames"])
            bboxes = d["bboxes"]
            q_t = d["q_t"]
            crops_224 = d["crops_224"]

        with np.load(sidecar_p, allow_pickle=False) as sd:
            e_t = sd["e_t"].astype(np.float32)
            track_ids = sd["track_ids"]
            is_fg = sd["is_foreground"]

        z_cls, logits_bin, logits_type = _infer_gend_crops(
            model, crops_224, device=device, batch_size=32
        )

        unique_tids = np.unique(track_ids)
        keep_tids: list[int] = []
        track_arrays: dict[str, np.ndarray] = {}
        keep_full_e = m["dataset"] in ("dfd", "celebdf")

        for tid in unique_tids:
            sel = np.where(track_ids == tid)[0]
            if len(sel) < 3:
                continue
            order = np.argsort(fi[sel])
            sel = sel[order]
            t_fi = fi[sel]
            t_e = e_t[sel]
            norms = np.linalg.norm(t_e, axis=-1, keepdims=True)
            t_e = t_e / np.maximum(norms, 1e-8)
            jitter = np.zeros((len(sel),), dtype=np.float32)
            if len(sel) > 1:
                jitter[1:] = np.clip(1.0 - np.sum(t_e[1:] * t_e[:-1], axis=-1), 0.0, 2.0)
            e_mean = t_e.mean(axis=0)
            e_mean = e_mean / max(float(np.linalg.norm(e_mean)), 1e-8)

            prefix = f"t{int(tid)}_"
            track_arrays[prefix + "frame_indices"] = t_fi.astype(np.int32)
            track_arrays[prefix + "timestamps"] = (t_fi / max(fps, 1.0)).astype(np.float32)
            track_arrays[prefix + "bboxes"] = bboxes[sel].astype(np.float32)
            track_arrays[prefix + "min_sides"] = np.minimum(bboxes[sel, 2], bboxes[sel, 3]).astype(
                np.float32
            )
            track_arrays[prefix + "q_t"] = q_t[sel].astype(np.float32)
            track_arrays[prefix + "z_cls"] = z_cls[sel]  # (T, 1024) float16
            track_arrays[prefix + "logits_bin"] = logits_bin[sel].astype(np.float32)
            track_arrays[prefix + "logits_type"] = logits_type[sel].astype(np.float32)
            track_arrays[prefix + "id_jitter"] = jitter
            track_arrays[prefix + "e_mean"] = e_mean.astype(np.float32)
            track_arrays[prefix + "is_fg"] = is_fg[sel].astype(bool)
            if keep_full_e:
                track_arrays[prefix + "e_t"] = t_e.astype(np.float16)
            keep_tids.append(int(tid))

        if not keep_tids:
            continue

        dst_p.parent.mkdir(parents=True, exist_ok=True)
        np.savez(
            dst_p,
            fps=np.float32(fps),
            total_frames=np.int32(total_frames),
            track_ids=np.asarray(keep_tids, dtype=np.int32),
            **track_arrays,
        )

        records.append({**m, "track_npz": rel_out.as_posix()})
    if not records:
        raise ValueError("未生成有效轨迹")
    (root / "track_index.json").write_text(json.dumps(records, indent=2), encoding="utf8")


if __name__ == "__main__":
    main()
