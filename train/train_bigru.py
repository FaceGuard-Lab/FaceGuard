"""固定 L/14 视觉特征，联合训练帧级真假、身份和类型预测。"""

from __future__ import annotations

import json
import time
from typing import Any

import torch
from torch.utils.data import DataLoader

from src.config import CACHE_ROOT, OUTPUTS_DIR
from src.local_detector.bigru import TempoLoss, TrackTempoNet
from train.calibrate import calibrate_from_validation
from train.sequences import (
    TrackTempoDataset,
    build_local_track_index,
    evaluate_validation,
)


def main():
    """从轨迹缓存训练时序网络，保留验证分数最高的模型用于校准。"""
    npz_root = CACHE_ROOT / "npz"
    OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)
    index_data = build_local_track_index(npz_root)
    torch.manual_seed(42)
    ds = TrackTempoDataset(
        ffpp_items=index_data["ffpp_train_items"],
        ffpp_pair_lookup=index_data["ffpp_train_pair_lookup"],
        dfd_items=index_data["dfd_train_items"],
        dfd_refs_by_actor=index_data["dfd_train_refs"],
        max_len=96,
        seed=42,
        samples_per_epoch=4800,
    )
    loader = DataLoader(ds, batch_size=32, shuffle=True, num_workers=0)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = TrackTempoNet(
        z_dim=1024,
        proj_dim=64,
        hidden_dim=64,
        backbone="bigru",
        use_quality_gate=True,
        use_frame_diff=True,
        ref_dropout_prob=0.50,
    ).to(device)
    loss_fn = TempoLoss()
    epochs = 12
    opt = torch.optim.AdamW(model.parameters(), lr=8e-4, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=5e-5)

    ckpt_path = OUTPUTS_DIR / "track_tempo_l14_bigru.pt"
    best_score = -1.0
    best_meta: dict[str, Any] = {}
    t_train = time.time()

    history=[]
    checkpoint = OUTPUTS_DIR / "train_bigru_resume.pt"
    start=0
    if checkpoint.exists():
        state=torch.load(checkpoint,map_location="cpu",weights_only=True)
        start=state["start"]
        best_score,best_meta,history=state["metrics"]
        opt.load_state_dict(state["opt"])
        torch.set_rng_state(state["rng"])
        torch.cuda.set_rng_state_all(state["cuda"])
        model.load_state_dict(state["model"])
        sched.load_state_dict(state["sched"])
        import numpy as np
        ds._rng=np.random.default_rng()
        ds._rng.bit_generator.state=state["dataset"]
    for ep in range(start,epochs):
        model.train()
        tot_loss, steps = 0.0, 0
        for batch in loader:
            opt.zero_grad(set_to_none=True)
            out = model(
                batch["z_cls"].to(device),
                batch["logits_bin"].to(device),
                batch["logits_type"].to(device),
                batch["q_t"].to(device),
                batch["id_feats"].to(device),
                mask=batch["mask"].to(device),
            )
            loss, _ = loss_fn(
                out,
                batch["y_frame"].to(device),
                batch["mask"].to(device),
                y_id=batch["y_id"].to(device),
                y_type=batch["y_type"].to(device),
            )
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            opt.step()
            tot_loss += float(loss.detach().item())
            steps += 1
        sched.step()

        model_cpu = model.to("cpu")
        val_m = evaluate_validation(
            model_cpu,
            index_data["spliced_val_items"],
            index_data["dfd_val_items"],
            index_data["dfd_val_refs"],
        )
        print(
            f"[l14_bigru] Ep {ep + 1:2d}/{epochs} | loss={tot_loss / max(steps, 1):.4f} | "
            f"val_F1={val_m['val_frame_f1']:.4f} | val_id_AUC={val_m['val_id_auroc']:.4f}",
            flush=True,
        )
        if val_m["score"] > best_score:
            best_score = val_m["score"]
            best_meta = {**val_m, "best_epoch": ep + 1, "train_seconds": round(time.time() - t_train, 1)}
            model_cpu.save_checkpoint(ckpt_path, meta={"variant": "l14_bigru", **best_meta})
        model.to(device)

        history.append(dict(epoch=ep+1,loss=tot_loss/steps,**val_m))
        state=dict(start=ep+1,metrics=(best_score,best_meta,history),opt=opt.state_dict(),
                   rng=torch.get_rng_state(),cuda=torch.cuda.get_rng_state_all(),model=model.state_dict(),sched=sched.state_dict(),dataset=ds._rng.bit_generator.state)
        tmp=checkpoint.with_suffix(".tmp")
        torch.save(state,tmp)
        tmp.replace(checkpoint)
        checkpoint.with_suffix(".json").write_text(json.dumps(history,indent=2))

    # 用验证集校准选中的权重。
    calib_l14_path = OUTPUTS_DIR / "calibration_params_l14.json"
    calibrate_from_validation(
        ckpt_path=ckpt_path,
        npz_root=npz_root,
        out_params_path=calib_l14_path,
        out_report_dir=OUTPUTS_DIR / "calib_l14_report",
    )

    (OUTPUTS_DIR / "bigru_training.json").write_text(json.dumps(best_meta, indent=2), encoding="utf8")


if __name__ == "__main__":
    main()
