"""分批处理对齐人脸，按输入顺序返回视觉向量、真假分数和篡改类型分数。"""

import numpy as np
import torch

from src.config import CLIP_MEAN, CLIP_STD

from .gend import GenDCLIP


@torch.inference_mode()
def _infer_gend_crops(
    model: GenDCLIP,
    crops_224: np.ndarray,
    device: str,
    batch_size: int = 128,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """接收 N 张 RGB 人脸，返回 N 行特征、两类真假分数和三类类型分数。输入为空时保留各输出的列数。"""
    if len(crops_224) == 0:
        return (
            np.zeros((0, model.hidden_size), dtype=np.float16),
            np.zeros((0, 2), dtype=np.float32),
            np.zeros((0, 3), dtype=np.float32),
        )
    mean = torch.tensor(CLIP_MEAN, device=device).view(1, 3, 1, 1)
    std = torch.tensor(CLIP_STD, device=device).view(1, 3, 1, 1)
    zs, l_bins, l_types = [], [], []
    for s in range(0, len(crops_224), batch_size):
        x = (
            torch.from_numpy(crops_224[s : s + batch_size])
            .to(device, non_blocking=True)
            .permute(0, 3, 1, 2)
            .float()
        )
        x = (x / 255.0 - mean) / std
        with torch.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=device.startswith("cuda")):
            out = model(x)
        zs.append(out["z_cls"].half().cpu().numpy())
        l_bins.append(out["logits_bin"].float().cpu().numpy())
        l_types.append(out["logits_type"].float().cpu().numpy())
    return np.concatenate(zs, axis=0), np.concatenate(l_bins, axis=0), np.concatenate(l_types, axis=0)
