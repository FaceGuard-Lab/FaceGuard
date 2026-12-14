"""用同源真假帧训练 L/14，按 DFD 非测试样本的 AUROC 选轮。"""

from __future__ import annotations

import gc
import json
import math
import time
from collections import defaultdict
from pathlib import Path
from typing import Any, Optional

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.metrics import roc_auc_score, roc_curve
from torch.utils.data import DataLoader, Dataset

from data.splits import parse_ffpp_identity
from src.config import CACHE_ROOT, CLIP_MEAN, CLIP_PATH, CLIP_STD, OUTPUTS_DIR
from src.local_detector.gend import GenDCLIP, GenDLoss, PairedSymmetricAugmentor


def compute_eer(y_true: np.ndarray, y_score: np.ndarray) -> float:
    """选取误报率与漏报率最接近的 ROC 点，以两者平均值估计等错误率。"""
    fpr, tpr, _ = roc_curve(y_true, y_score)
    fnr = 1.0 - tpr
    idx = int(np.nanargmin(np.abs(fnr - fpr)))
    return float(0.5 * (fpr[idx] + fnr[idx]))


def eval_binary_metrics(records: list[dict[str, Any]]) -> dict[str, Any]:
    """按视频计算 AUROC 和等错误率。样本仅含一类时，两个指标均返回空值。"""
    y_true = np.array([r["label"] for r in records], dtype=np.int32)
    y_score = np.array([r["score"] for r in records], dtype=np.float64)
    if len(np.unique(y_true)) < 2:
        return {"auroc": None, "eer": None, "n": len(records)}
    return {
        "auroc": round(float(roc_auc_score(y_true, y_score)), 5),
        "eer": round(compute_eer(y_true, y_score), 5),
        "n": int(len(records)),
        "n_pos": int((y_true == 1).sum()),
        "n_neg": int((y_true == 0).sum()),
    }


class PairedFFPPDataset(Dataset):
    """RAM-cached paired (Real, Fake) dataset from FF++ train with symmetric augmentation."""

    def __init__(
        self,
        pairs: list[dict[str, Any]],
        crop_store: dict[str, np.ndarray],
        enable_degradation: bool,
        seed: int = 42,
    ) -> None:
        self.pairs = pairs
        self.crop_store = crop_store
        self.augmentor = PairedSymmetricAugmentor(seed=seed, enable_degradation=enable_degradation)
        self.base_seed = seed
        self._worker_rng: Optional[np.random.Generator] = None

    def __len__(self) -> int:
        return len(self.pairs)

    def __getitem__(self, idx: int):
        if self._worker_rng is None:
            winfo = torch.utils.data.get_worker_info()
            wid = winfo.id if winfo is not None else 0
            self._worker_rng = np.random.default_rng(self.base_seed + wid * 10007)
        item = self.pairs[idx]
        real_crop = self.crop_store[item["real_key"]][item["real_idx"]]
        fake_crop = self.crop_store[item["fake_key"]][item["fake_idx"]]

        params = self.augmentor.sample_params(self._worker_rng)
        r_aug = self.augmentor.apply_with_params(real_crop, params)
        f_aug = self.augmentor.apply_with_params(fake_crop, params)
        return r_aug, f_aug, 0, 1, 0, int(item["fake_type_id"])


def _collate_pairs(batch):
    """交替排列同源真帧和假帧，保持成对损失所需的顺序，再执行 CLIP 归一化。"""
    imgs, y_bin, y_type = [], [], []
    for r_img, f_img, rb, fb, rt, ft in batch:
        imgs.append(r_img)
        imgs.append(f_img)
        y_bin.extend([rb, fb])
        y_type.extend([rt, ft])
    arr = np.stack(imgs, axis=0)  # (2B, 224, 224, 3) uint8
    x = torch.from_numpy(arr).permute(0, 3, 1, 2).float() / 255.0
    mean = torch.tensor(CLIP_MEAN, dtype=torch.float32).view(1, 3, 1, 1)
    std = torch.tensor(CLIP_STD, dtype=torch.float32).view(1, 3, 1, 1)
    x = (x - mean) / std
    return x, torch.tensor(y_bin, dtype=torch.long), torch.tensor(y_type, dtype=torch.long)


def build_ffpp_train_pairs(manifest: list[dict[str, Any]]) -> tuple[list[dict], dict[str, np.ndarray]]:
    """Preload FF++ train foreground 224x224 crops into RAM and pair exact (Real, Fake) frames."""
    train_items = [m for m in manifest if m["dataset"] == "ffpp" and m["split"] == "train"]
    crop_store: dict[str, np.ndarray] = {}
    frame_lookup: dict[str, dict[int, int]] = {}

    for m in train_items:
        p = Path(m["out_npz"])
        sidecar_p = p.with_suffix(".track.npz")
        if not p.is_file():
            continue
        with np.load(p, allow_pickle=False) as d:
            fi = d["frame_indices"]
            crops = d["crops_224"]
        if sidecar_p.is_file():
            with np.load(sidecar_p, allow_pickle=False) as sd:
                is_fg = sd["is_foreground"]
        else:
            is_fg = np.ones((len(fi),), dtype=bool)
        if len(fi) == 0:
            continue
        # Subsample to 32 uniform frame slots (every 2nd unique frame) for GenD training
        fg_idx = np.where(is_fg)[0]
        if len(fg_idx) == 0:
            fg_idx = np.arange(len(fi))
        # Deduplicate per frame (keep first foreground per frame)
        seen_f: dict[int, int] = {}
        for k in fg_idx:
            fnum = int(fi[k])
            if fnum not in seen_f:
                seen_f[fnum] = int(k)
        sorted_frames = sorted(seen_f.keys())
        # Keep up to 32 evenly spaced frames
        if len(sorted_frames) > 32:
            pick = np.linspace(0, len(sorted_frames) - 1, 32, dtype=int)
            sorted_frames = [sorted_frames[i] for i in pick]

        key = f"{m['method']}__{m['clip']}"
        sel_indices = [seen_f[f] for f in sorted_frames]
        crop_store[key] = np.ascontiguousarray(crops[sel_indices])
        frame_lookup[key] = {f: i for i, f in enumerate(sorted_frames)}

    pairs: list[dict[str, Any]] = []
    for m in train_items:
        if m["method"] == "original":
            continue
        fake_key = f"{m['method']}__{m['clip']}"
        orig_id = m["clip"].split("_")[0]
        real_key = f"original__{orig_id}"
        if fake_key not in frame_lookup or real_key not in frame_lookup:
            continue
        id_info = parse_ffpp_identity(m["method"], m["clip"])
        fake_type_id = 1 if id_info["forgery_type"] == "IDENTITY_SWAP" else 2

        real_frames = frame_lookup[real_key]
        fake_frames = frame_lookup[fake_key]
        real_sorted = sorted(real_frames.keys())
        for f_fake, f_local_idx in fake_frames.items():
            if f_fake in real_frames:
                r_local_idx = real_frames[f_fake]
            elif real_sorted:
                nearest = min(real_sorted, key=lambda rf: abs(rf - f_fake))
                r_local_idx = real_frames[nearest]
            else:
                continue
            pairs.append(
                {
                    "real_key": real_key,
                    "real_idx": r_local_idx,
                    "fake_key": fake_key,
                    "fake_idx": f_local_idx,
                    "method": m["method"],
                    "fake_type_id": fake_type_id,
                }
            )
    print(
        f"[gend_train] Preloaded {len(crop_store)} train clips -> {len(pairs)} (Real, Fake) pairs",
        flush=True,
    )
    return pairs, crop_store


def load_eval_clip_crops(
    manifest: list[dict[str, Any]],
    target_buckets: Optional[set[str]] = None,
    max_frames: int = 32,
) -> dict[str, list[dict[str, Any]]]:
    """Load 32 uniform foreground 224x224 crops per eval video for rapid A100 benchmarking."""
    buckets: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for m in manifest:
        ds, sp, method = m["dataset"], m["split"], m["method"]
        if ds == "ffpp" and sp == "test":
            bucket = "faceshifter_test" if method == "FaceShifter" else "ffpp_test"
            label = 0 if method == "original" else 1
        elif ds == "dfd" and sp in ("train", "val", "test"):
            bucket = "dfd_nontest_val" if sp in ("train", "val") else "dfd_test10"
            label = 0 if method == "DFD_real" else 1
        elif ds == "celebdf" and sp == "test518":
            bucket = "celebdf_518"
            label = int(m["celeb_label"])
        else:
            continue

        if target_buckets is not None and bucket not in target_buckets:
            # Also load ffpp_test originals if faceshifter_test is requested
            if not (
                bucket == "ffpp_test" and method == "original" and "faceshifter_test" in target_buckets
            ):
                continue

        p = Path(m["out_npz"])
        sidecar_p = p.with_suffix(".track.npz")
        if not p.is_file():
            continue
        with np.load(p, allow_pickle=False) as d:
            fi = d["frame_indices"]
            if len(fi) == 0:
                continue
            crops = d["crops_224"]
        if sidecar_p.is_file():
            with np.load(sidecar_p, allow_pickle=False) as sd:
                is_fg = sd["is_foreground"]
        else:
            is_fg = np.ones((len(fi),), dtype=bool)
        fg_idx = np.where(is_fg)[0]
        if len(fg_idx) == 0:
            fg_idx = np.arange(len(fi))
        if len(fg_idx) > max_frames:
            pick = np.linspace(0, len(fg_idx) - 1, max_frames, dtype=int)
            fg_idx = fg_idx[pick]
        buckets[bucket].append(
            {
                "video_id": m["video_id"],
                "method": method,
                "clip": m["clip"],
                "label": label,
                "crops": np.ascontiguousarray(crops[fg_idx]),
            }
        )

    if target_buckets is None or "faceshifter_test" in target_buckets:
        ffpp_test_reals = [x for x in buckets["ffpp_test"] if x["method"] == "original"]
        buckets["faceshifter_test"].extend(ffpp_test_reals)
    if target_buckets is None or "dfd_all" in target_buckets:
        buckets["dfd_all"] = buckets["dfd_nontest_val"] + buckets["dfd_test10"]

    for k, v in buckets.items():
        print(f"[eval_cache] {k}: {len(v)} videos", flush=True)
    return buckets


@torch.inference_mode()
def evaluate_model_on_clips(
    model: nn.Module,
    clips: list[dict[str, Any]],
    device: str = "cuda",
    batch_size: int = 128,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """Compute video-level AUROC/EER + per-video prediction records in streaming mini-chunks (<20MB RAM)."""
    model.eval()
    mean = torch.tensor(CLIP_MEAN, device=device).view(1, 3, 1, 1)
    std = torch.tensor(CLIP_STD, device=device).view(1, 3, 1, 1)

    records: list[dict[str, Any]] = []
    if not clips:
        return {"auroc": None, "eer": None, "n": 0}, []

    chunk_size = 4
    for i in range(0, len(clips), chunk_size):
        sub = clips[i : i + chunk_size]
        batch_crops = [c["crops"] for c in sub]
        stacked = np.concatenate(batch_crops, axis=0)
        probs = np.zeros((len(stacked),), dtype=np.float32)

        for s in range(0, len(stacked), batch_size):
            part = stacked[s : s + batch_size]
            x = torch.from_numpy(part).to(device=device, non_blocking=True).permute(0, 3, 1, 2).float()
            x = (x / 255.0 - mean) / std
            with torch.autocast(
                device_type="cuda", dtype=torch.bfloat16, enabled=device.startswith("cuda")
            ):
                logits = model(x)["logits_bin"]
            probs[s : s + len(part)] = F.softmax(logits.float(), dim=-1)[:, 1].cpu().numpy()

        offset = 0
        for c, arr in zip(sub, batch_crops):
            n_f = len(arr)
            v_score = float(probs[offset : offset + n_f].mean())
            offset += n_f
            records.append(
                {
                    "video_id": c["video_id"],
                    "method": c["method"],
                    "clip": c["clip"],
                    "label": int(c["label"]),
                    "score": round(v_score, 6),
                }
            )

    metrics = eval_binary_metrics(records)
    return metrics, records


def train_gend(
    train_pairs: list[dict],
    crop_store: dict[str, np.ndarray],
    dfd_monitor_clips: list[dict],
    out_ckpt_path: Path,
    epochs: int = 8,
    batch_pairs: int = 64,
    grad_accum: int = 1,
    device: str = "cuda",
) -> dict[str, Any]:
    """在 FF++ 帧对上更新视觉模型，用 DFD 监控集选轮。最佳增量供推理使用，逐轮断点另存优化器和随机状态。"""
    torch.cuda.empty_cache()
    variant_name = "gend_l14_sym"
    backbone_name = str(CLIP_PATH)
    mode = "gend"
    torch.manual_seed(42)
    model = GenDCLIP(backbone_name=backbone_name, mode=mode).to(device)
    pstats = model.parameter_stats()
    print(f"[{variant_name}] Params: {pstats}", flush=True)

    loss_fn = GenDLoss(
        alpha_align=0.1,
        beta_uniform=0.5,
        gamma_type=0.2,
    )

    trainable_params = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.Adam(trainable_params, lr=1e-5, betas=(0.9, 0.999), weight_decay=0.0)

    ds = PairedFFPPDataset(train_pairs, crop_store, enable_degradation=True, seed=42)
    epoch_pair_budget = min(23040, len(ds))
    sampler = torch.utils.data.RandomSampler(ds, replacement=False, num_samples=epoch_pair_budget)
    loader = DataLoader(
        ds,
        batch_size=batch_pairs,
        sampler=sampler,
        num_workers=2,
        pin_memory=True,
        collate_fn=_collate_pairs,
        drop_last=True,
    )

    best_dfd_auroc = -1.0
    best_epoch = 0
    history: list[dict[str, Any]] = []

    eff_steps_per_epoch = max(len(loader) // max(grad_accum, 1), 1)
    total_steps = max(epochs * eff_steps_per_epoch, 1)
    warmup_steps = max(eff_steps_per_epoch, 1)
    decay_steps = max(total_steps - warmup_steps, 1)
    global_step = 0
    eval_bs = 64

    checkpoint = OUTPUTS_DIR / "train_gend_resume.pt"
    start=0
    if checkpoint.exists():
        state=torch.load(checkpoint,map_location="cpu",weights_only=True)
        start=state["start"]
        best_epoch,best_dfd_auroc,global_step,history=state["metrics"]
        optimizer.load_state_dict(state["opt"])
        torch.set_rng_state(state["rng"])
        torch.cuda.set_rng_state_all(state["cuda"])
        model.load_state_dict(state["delta"],strict=False)
    for epoch in range(start,epochs):
        t0 = time.time()
        model.train()
        running_loss = 0.0
        steps = 0
        optimizer.zero_grad(set_to_none=True)
        for step, (x, yb, yt) in enumerate(loader):
            if global_step < warmup_steps:
                frac = (global_step + 1) / float(warmup_steps)
                cur_lr = 1e-5 + (3e-4 - 1e-5) * frac
            else:
                progress = min((global_step - warmup_steps) / float(decay_steps), 1.0)
                cur_lr = 1e-5 + 0.5 * (3e-4 - 1e-5) * (1.0 + math.cos(math.pi * progress))
            for pg in optimizer.param_groups:
                pg["lr"] = cur_lr

            x = x.to(device, non_blocking=True)
            yb = yb.to(device, non_blocking=True)
            yt = yt.to(device, non_blocking=True)

            with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                out = model(x)
                loss_raw, _ = loss_fn(out["z_cls"], out["logits_bin"], out["logits_type"], yb, yt)
                loss = loss_raw / float(grad_accum)
            loss.backward()

            if (step + 1) % grad_accum == 0 or (step + 1) == len(loader):
                optimizer.step()
                optimizer.zero_grad(set_to_none=True)
                global_step += 1

            running_loss += float(loss_raw.detach().item())
            steps += 1

        dfd_metrics, _ = evaluate_model_on_clips(
            model, dfd_monitor_clips, device=device, batch_size=eval_bs
        )
        dfd_auc = float(dfd_metrics["auroc"] or 0.0)
        dt = time.time() - t0
        row = {
            "epoch": epoch + 1,
            "train_loss": round(running_loss / max(steps, 1), 5),
            "dfd_nontest_auroc": dfd_auc,
            "dfd_nontest_eer": dfd_metrics["eer"],
            "seconds": round(dt, 1),
        }
        history.append(row)
        print(
            f"[{variant_name}] Epoch {epoch + 1}/{epochs} | loss={row['train_loss']:.4f} | DFD_monitor_AUROC={dfd_auc:.4f} ({dt:.1f}s)",
            flush=True,
        )

        if dfd_auc > best_dfd_auroc:
            best_dfd_auroc = dfd_auc
            best_epoch = epoch + 1
            model.save_delta_checkpoint(
                out_ckpt_path,
                meta={
                    "variant": variant_name,
                    "best_epoch": best_epoch,
                    "dfd_monitor_auroc": best_dfd_auroc,
                    "pstats": pstats,
                },
            )

        state=dict(start=epoch+1,metrics=(best_epoch,best_dfd_auroc,global_step,history),opt=optimizer.state_dict(),
                   rng=torch.get_rng_state(),cuda=torch.cuda.get_rng_state_all(),delta=model.delta_state_dict())
        tmp=checkpoint.with_suffix(".tmp")
        torch.save(state,tmp)
        tmp.replace(checkpoint)
        checkpoint.with_suffix(".json").write_text(json.dumps(history,indent=2))

    del model, optimizer
    gc.collect()
    torch.cuda.empty_cache()
    return {
        "variant": variant_name,
        "backbone": backbone_name,
        "mode": mode,
        "enable_sym_deg": True,
        "pstats": pstats,
        "best_epoch": best_epoch,
        "best_dfd_monitor_auroc": best_dfd_auroc,
        "history": history,
        "ckpt_path": str(out_ckpt_path),
    }


def main():
    """构造 DFD 监控子集和 FF++ 训练帧对，保存最优增量权重及逐轮指标。"""
    manifest = json.loads((CACHE_ROOT / "extract_manifest.json").read_text(encoding="utf8"))
    OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)
    dfd_raw = load_eval_clip_crops(manifest, target_buckets={"dfd_nontest_val"}, max_frames=32)[
        "dfd_nontest_val"
    ]
    dfd_reals = [c for c in dfd_raw if c["label"] == 0][:200]
    dfd_fakes = [c for c in dfd_raw if c["label"] == 1][:200]
    dfd_monitor = dfd_reals + dfd_fakes
    del dfd_raw
    gc.collect()
    print(f"[eval_cache] dfd_monitor balanced subset: {len(dfd_monitor)} clips", flush=True)

    train_pairs, crop_store = build_ffpp_train_pairs(manifest)

    if not dfd_reals or not dfd_fakes or not train_pairs:
        raise ValueError("缺少 FF++ 训练样本或 DFD 选轮样本")
    result = train_gend(
        train_pairs,
        crop_store,
        dfd_monitor,
        OUTPUTS_DIR / "gend_l14_sym_delta.pt",
        epochs=8,
        batch_pairs=32,
        grad_accum=2,
    )
    (OUTPUTS_DIR / "gend_training.json").write_text(json.dumps(result, indent=2), encoding="utf8")


if __name__ == "__main__":
    main()
