"""按视频汇总同一片段的单帧鉴伪分数。"""

import argparse
import json
from pathlib import Path

import torch

from src.config import CACHE_ROOT, CLIP_PATH, OUTPUTS_DIR, WEIGHTS
from train.train_gend import GenDCLIP, evaluate_model_on_clips, load_eval_clip_crops


def main():
    """逐组加载测试视频的人脸，分别保存评测指标与逐视频分数。"""
    cli = argparse.ArgumentParser()
    cli.add_argument("--weights", type=Path, default=WEIGHTS)
    model = GenDCLIP(str(CLIP_PATH))
    model.load_delta_checkpoint(cli.parse_args().weights / "gend_l14_sym_delta.pt")
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model.to(device).eval()
    manifest = json.loads((CACHE_ROOT / "extract_manifest.json").read_text(encoding="utf8"))
    OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)
    for split in ("ffpp_test", "faceshifter_test", "dfd_test10", "celebdf_518"):
        clips = load_eval_clip_crops(manifest, target_buckets={split})[split]
        stats, records = evaluate_model_on_clips(model, clips, device=device, batch_size=32)
        (OUTPUTS_DIR / (split + ".json")).write_text(
            json.dumps({"metrics": stats, "predictions": records}), encoding="utf8"
        )


if __name__ == "__main__":
    main()
