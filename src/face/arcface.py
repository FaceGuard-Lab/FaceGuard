"""用 ArcFace 提取身份向量，计算参考照相似度与相邻帧的身份变化。"""

from __future__ import annotations

from pathlib import Path
from typing import Optional

import numpy as np
import onnxruntime as ort

from ..config import get_arcface_onnx_path


def l2_normalize(x: np.ndarray, axis: int = -1, eps: float = 1e-8) -> np.ndarray:
    """按 L2 范数归一化身份向量，便于用点积计算余弦相似度。"""
    norm = np.linalg.norm(x, axis=axis, keepdims=True)
    return x / np.maximum(norm, eps)


def compute_identity_signals(
    e_seq: np.ndarray,
    ref_bank: Optional[np.ndarray] = None,
) -> np.ndarray:
    """Compute per-frame 4D identity features [s_id_mean, s_id_max, has_ref, id_jitter].

    Args:
        e_seq: (T, D) L2-normalized ArcFace embeddings along a tracklet.
        ref_bank: Optional (K, D) L2-normalized reference embeddings for target identity.

    Returns:
        (T, 4) float32 array. When ref_bank is None/empty, [0:3] are 0.0 while id_jitter
        is still computed across consecutive frames.
    """
    e = np.asarray(e_seq, dtype=np.float32)
    if e.ndim == 1:
        e = e[None, :]
    T = e.shape[0]
    e = l2_normalize(e, axis=-1)

    jitter = np.zeros((T,), dtype=np.float32)
    if T > 1:
        cos_adj = np.sum(e[1:] * e[:-1], axis=-1)
        jitter[1:] = np.clip(1.0 - cos_adj, 0.0, 2.0)

    out = np.zeros((T, 4), dtype=np.float32)
    out[:, 3] = jitter

    if ref_bank is not None and len(ref_bank) > 0:
        r = l2_normalize(np.asarray(ref_bank, dtype=np.float32), axis=-1)
        if r.ndim == 1:
            r = r[None, :]
        r_mean = l2_normalize(r.mean(axis=0, keepdims=True), axis=-1)[0]
        s_mean = np.clip(e @ r_mean, -1.0, 1.0)
        s_max = np.clip((e @ r.T).max(axis=-1), -1.0, 1.0)
        out[:, 0] = s_mean
        out[:, 1] = s_max
        out[:, 2] = 1.0
    return out


class ArcFaceEmbedder:
    """ONNXRuntime wrapper for InsightFace w600k_r50.onnx (112x112 RGB -> 512-d L2 embedding)."""

    def __init__(
        self,
        onnx_path: Optional[Path | str] = None,
        providers: Optional[list[str]] = None,
    ) -> None:
        self.onnx_path = Path(onnx_path) if onnx_path else get_arcface_onnx_path()
        if not self.onnx_path.is_file():
            raise FileNotFoundError(
                f"ArcFace ONNX not found at {self.onnx_path}. Please place w600k_r50.onnx in weights/."
            )
        if providers is None:
            avail = ort.get_available_providers()
            providers = (
                ["CUDAExecutionProvider", "CPUExecutionProvider"]
                if "CUDAExecutionProvider" in avail
                else ["CPUExecutionProvider"]
            )
        sess_opts = ort.SessionOptions()
        sess_opts.log_severity_level = 3
        sess_opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        self.session = ort.InferenceSession(
            str(self.onnx_path), sess_options=sess_opts, providers=providers
        )
        self.input_name = self.session.get_inputs()[0].name
        self.output_name = self.session.get_outputs()[0].name

    def embed_crops(
        self, crops_112_rgb: np.ndarray | list[np.ndarray], batch_size: int = 64
    ) -> np.ndarray:
        """Compute L2-normalized (N, 512) embeddings from 112x112 RGB uint8 crops."""
        if isinstance(crops_112_rgb, list):
            if len(crops_112_rgb) == 0:
                return np.zeros((0, 512), dtype=np.float32)
            arr = np.stack(crops_112_rgb, axis=0)
        else:
            arr = np.asarray(crops_112_rgb)
        if arr.size == 0:
            return np.zeros((0, 512), dtype=np.float32)
        if arr.ndim == 3:
            arr = arr[None, ...]

        # (N, H, W, 3) RGB -> (N, 3, 112, 112) normalized to [-1, 1]
        x = arr.transpose(0, 3, 1, 2).astype(np.float32)
        x = (x - 127.5) / 127.5

        outs = []
        for i in range(0, len(x), batch_size):
            batch = np.ascontiguousarray(x[i : i + batch_size])
            emb = self.session.run([self.output_name], {self.input_name: batch})[0]
            outs.append(emb.astype(np.float32))
        stacked = np.concatenate(outs, axis=0)
        return l2_normalize(stacked, axis=-1)
