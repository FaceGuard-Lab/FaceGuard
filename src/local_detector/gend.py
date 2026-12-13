"""GenD-CLIP: CLIP vision backbone with LayerNorm-only fine-tuning and L2-normalized features."""

from __future__ import annotations

import math
from pathlib import Path
from typing import Literal, Optional

import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from ..config import CLIP_MEAN, CLIP_STD

GEND_TYPE_LABELS = ("REAL", "IDENTITY_SWAP", "REENACTMENT")
AdapterMode = Literal["gend"]


def preprocess_224_batch(crops_rgb: np.ndarray | list[np.ndarray]) -> torch.Tensor:
    """Convert uint8 (N, 224, 224, 3) RGB crops to normalized float32 tensor (N, 3, 224, 224)."""
    if isinstance(crops_rgb, list):
        arr = np.stack(crops_rgb, axis=0)
    else:
        arr = np.asarray(crops_rgb)
    if arr.ndim == 3:
        arr = arr[None, ...]
    x = torch.from_numpy(np.ascontiguousarray(arr)).permute(0, 3, 1, 2).float() / 255.0
    mean = torch.tensor(CLIP_MEAN, dtype=torch.float32).view(1, 3, 1, 1)
    std = torch.tensor(CLIP_STD, dtype=torch.float32).view(1, 3, 1, 1)
    return (x - mean) / std


class PairedSymmetricAugmentor:
    """Apply identical random spatial/degradation transforms to paired (Real, Fake) 224x224 crops.

    Includes random horizontal flip, brightness/contrast jitter, Gaussian blur,
    random downscale to 48..96px then upsample back to 224x224, and JPEG compression.
    """

    def __init__(self, seed: int = 42, enable_degradation: bool = True) -> None:
        self.rng = np.random.default_rng(seed)
        self.enable_degradation = bool(enable_degradation)

    def sample_params(self, rng: Optional[np.random.Generator] = None) -> dict:
        r = rng or self.rng
        return {
            "hflip": bool(r.random() < 0.5),
            "brightness": float(r.uniform(0.88, 1.12)) if r.random() < 0.5 else 1.0,
            "contrast": float(r.uniform(0.88, 1.12)) if r.random() < 0.5 else 1.0,
            "blur_sigma": float(r.uniform(0.3, 1.6))
            if (self.enable_degradation and r.random() < 0.35)
            else 0.0,
            "downscale_px": int(r.integers(48, 97))
            if (self.enable_degradation and r.random() < 0.35)
            else 0,
            "jpeg_q": int(r.integers(30, 91)) if (self.enable_degradation and r.random() < 0.45) else 0,
            "interp": int(r.choice([cv2.INTER_LINEAR, cv2.INTER_CUBIC, cv2.INTER_AREA])),
        }

    def apply_with_params(self, img_rgb: np.ndarray, params: dict) -> np.ndarray:
        out = np.asarray(img_rgb, dtype=np.uint8).copy()
        if params["hflip"]:
            out = np.ascontiguousarray(out[:, ::-1, :])
        if params["brightness"] != 1.0 or params["contrast"] != 1.0:
            f = out.astype(np.float32)
            mean = f.mean(axis=(0, 1), keepdims=True)
            f = (f - mean) * params["contrast"] + mean * params["brightness"]
            out = np.clip(f, 0, 255).astype(np.uint8)
        if params["blur_sigma"] > 0.0:
            sigma = params["blur_sigma"]
            k = 2 * int(math.ceil(3.0 * sigma)) + 1
            out = cv2.GaussianBlur(out, (k, k), sigmaX=sigma, sigmaY=sigma)
        if params["downscale_px"] > 0:
            sz = int(params["downscale_px"])
            small = cv2.resize(out, (sz, sz), interpolation=cv2.INTER_AREA)
            out = cv2.resize(small, (224, 224), interpolation=params["interp"])
        if params["jpeg_q"] > 0:
            bgr = cv2.cvtColor(out, cv2.COLOR_RGB2BGR)
            ok, enc = cv2.imencode(".jpg", bgr, [int(cv2.IMWRITE_JPEG_QUALITY), int(params["jpeg_q"])])
            if ok:
                dec = cv2.imdecode(enc, cv2.IMREAD_COLOR)
                out = cv2.cvtColor(dec, cv2.COLOR_BGR2RGB)
        return out

    def augment_pair(
        self,
        real_rgb: np.ndarray,
        fake_rgb: np.ndarray,
        rng: Optional[np.random.Generator] = None,
    ) -> tuple[np.ndarray, np.ndarray, dict]:
        params = self.sample_params(rng=rng)
        return (
            self.apply_with_params(real_rgb, params),
            self.apply_with_params(fake_rgb, params),
            params,
        )


class GenDCLIP(nn.Module):
    """CLIP Vision encoder adapted via LayerNorm tuning with L2-normalized feature heads."""

    def __init__(
        self,
        backbone_name: str = "openai/clip-vit-large-patch14",
        mode: AdapterMode = "gend",
        vision_model: Optional[nn.Module] = None,
        local_files_only: bool = True,
    ) -> None:
        super().__init__()
        self.backbone_name = backbone_name
        self.mode = mode

        if vision_model is None:
            from transformers import CLIPVisionModel

            vision_model = CLIPVisionModel.from_pretrained(
                backbone_name,
                local_files_only=local_files_only,
            )

        self.vision = vision_model
        hidden_size = int(self.vision.config.hidden_size)
        self.hidden_size = hidden_size
        self.use_l2_norm = mode == "gend"

        # Binary forgery head: [real, fake]
        self.head_binary = nn.Linear(hidden_size, 2)
        # 3-class auxiliary semantic head: [REAL, IDENTITY_SWAP, REENACTMENT]
        self.head_type = nn.Linear(hidden_size, 3)

        self._configure_trainable_params(mode)

    def _configure_trainable_params(self, mode: AdapterMode) -> None:
        for p in self.vision.parameters():
            p.requires_grad = False

        if mode != "gend":
            raise ValueError(mode)
        for m in self.vision.modules():
            if isinstance(m, nn.LayerNorm):
                for p in m.parameters():
                    p.requires_grad = True

        for p in self.head_binary.parameters():
            p.requires_grad = True
        for p in self.head_type.parameters():
            p.requires_grad = True

    def parameter_stats(self) -> dict[str, int | float]:
        total = sum(p.numel() for p in self.parameters())
        trainable = sum(p.numel() for p in self.parameters() if p.requires_grad)
        vision_total = sum(p.numel() for p in self.vision.parameters())
        vision_trainable = sum(p.numel() for p in self.vision.parameters() if p.requires_grad)
        return {
            "total_params": int(total),
            "trainable_params": int(trainable),
            "trainable_pct": round(100.0 * trainable / max(total, 1), 4),
            "vision_total_params": int(vision_total),
            "vision_trainable_params": int(vision_trainable),
            "vision_trainable_pct": round(100.0 * vision_trainable / max(vision_total, 1), 4),
        }

    def forward(
        self,
        pixel_values: torch.Tensor,
        output_attentions: bool = False,
    ) -> dict[str, torch.Tensor]:
        out = self.vision(
            pixel_values=pixel_values,
            output_attentions=output_attentions,
            return_dict=True,
        )
        cls_raw = out.pooler_output.float()
        z_cls = F.normalize(cls_raw, p=2, dim=-1) if self.use_l2_norm else cls_raw
        logits_bin = self.head_binary(z_cls)
        logits_type = self.head_type(z_cls)
        result = {
            "z_cls": z_cls,
            "logits_bin": logits_bin,
            "logits_type": logits_type,
        }
        if output_attentions and out.attentions is not None:
            result["attentions"] = out.attentions
        return result

    def delta_state_dict(self) -> dict[str, torch.Tensor]:
        """Extract only trainable parameters (< 2 MB) for lightweight persistence."""
        return {k: v.detach().cpu().clone() for k, v in self.named_parameters() if v.requires_grad}

    def save_delta_checkpoint(self, path: Path | str, meta: Optional[dict] = None) -> Path:
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "backbone_name": self.backbone_name,
            "mode": self.mode,
            "hidden_size": self.hidden_size,
            "delta_state": self.delta_state_dict(),
            "meta": meta or {},
        }
        torch.save(payload, p)
        return p

    def load_delta_checkpoint(self, path: Path | str, map_location: str = "cpu") -> dict:
        ckpt = torch.load(path, map_location=map_location, weights_only=True)
        delta = ckpt["delta_state"] if "delta_state" in ckpt else ckpt
        required = {name for name, p in self.named_parameters() if p.requires_grad}
        if required - delta.keys():
            raise ValueError("增量权重缺少参数: " + str(sorted(required - delta.keys())))
        missing, unexpected = self.load_state_dict(delta, strict=False)
        if unexpected:
            raise RuntimeError(f"Unexpected keys in delta checkpoint: {unexpected}")
        return ckpt.get("meta", {}) if isinstance(ckpt, dict) else {}


class GenDLoss(nn.Module):
    """L_GenD = L_CE + alpha * L_align(z) + beta * L_uniform(z) + gamma * L_CE^type."""

    def __init__(
        self,
        alpha_align: float = 0.1,
        beta_uniform: float = 0.5,
        gamma_type: float = 0.2,
    ) -> None:
        super().__init__()
        self.alpha_align = float(alpha_align)
        self.beta_uniform = float(beta_uniform)
        self.gamma_type = float(gamma_type)

    @staticmethod
    def alignment_loss(z: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
        z_f = F.normalize(z.float(), p=2, dim=-1)
        sq_dist = torch.cdist(z_f, z_f, p=2).pow(2)
        same_class = labels.unsqueeze(0) == labels.unsqueeze(1)
        eye = torch.eye(len(labels), device=labels.device, dtype=torch.bool)
        pos_mask = same_class & (~eye)
        if not pos_mask.any():
            return z_f.sum() * 0.0
        return sq_dist[pos_mask].mean()

    @staticmethod
    def uniformity_loss(z: torch.Tensor, t: float = 2.0) -> torch.Tensor:
        z_f = F.normalize(z.float(), p=2, dim=-1)
        n = z_f.shape[0]
        if n < 2:
            return z_f.sum() * 0.0
        sq_dist = torch.cdist(z_f, z_f, p=2).pow(2)
        eye = torch.eye(n, device=z_f.device, dtype=torch.bool)
        off_diag = sq_dist[~eye]
        # LogSumExp trick for numerical stability
        log_mean_exp = torch.logsumexp(-t * off_diag, dim=0) - math.log(float(off_diag.numel()))
        return log_mean_exp

    def forward(
        self,
        z_cls: torch.Tensor,
        logits_bin: torch.Tensor,
        logits_type: Optional[torch.Tensor],
        y_bin: torch.Tensor,
        y_type: Optional[torch.Tensor] = None,
    ) -> tuple[torch.Tensor, dict[str, float]]:
        ce_bin = F.cross_entropy(logits_bin.float(), y_bin.long())
        loss = ce_bin

        l_align = torch.tensor(0.0, device=logits_bin.device)
        l_unif = torch.tensor(0.0, device=logits_bin.device)
        if self.alpha_align > 0.0:
            l_align = self.alignment_loss(z_cls, y_bin)
            loss = loss + self.alpha_align * l_align
        if self.beta_uniform > 0.0:
            l_unif = self.uniformity_loss(z_cls)
            loss = loss + self.beta_uniform * l_unif

        l_type = torch.tensor(0.0, device=logits_bin.device)
        if self.gamma_type > 0.0 and logits_type is not None and y_type is not None:
            valid_mask = y_type >= 0
            if valid_mask.any():
                l_type = F.cross_entropy(logits_type[valid_mask].float(), y_type[valid_mask].long())
                loss = loss + self.gamma_type * l_type

        metrics = {
            "loss_total": float(loss.detach().item()),
            "loss_ce": float(ce_bin.detach().item()),
            "loss_align": float(l_align.detach().item()),
            "loss_uniform": float(l_unif.detach().item()),
            "loss_type": float(l_type.detach().item()),
        }
        return loss, metrics
