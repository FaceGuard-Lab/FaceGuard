"""依照固定的混剪清单恢复验证和测试视频，再提取轨迹。"""

import argparse
import json
from pathlib import Path

from src.config import CACHE_ROOT, ROOT, YUNET_ONNX_PATH, get_arcface_onnx_path

from .extract import build_extraction_tasks, run_parallel_extraction
from .splice import _reconstruct_one_spliced


def main():
    """先还原固定混剪，再为所有数据源建立提取任务并写出样本清单。"""
    cli = argparse.ArgumentParser()
    cli.add_argument("datasets", type=Path)
    cli.add_argument("--workers", type=int, default=4)
    args = cli.parse_args()
    root = args.datasets.resolve()
    manifest = json.loads((ROOT / "data/manifests/spliced.json").read_text(encoding="utf8"))
    for split, rows in manifest.items():
        target = CACHE_ROOT / "spliced" / split
        target.mkdir(parents=True, exist_ok=True)
        for row in rows:
            path = target / (row["video_id"] + ".mp4")
            _reconstruct_one_spliced((row, root / "FaceForensics++", path))
            row["video_path"] = str(path)
    tasks = build_extraction_tasks(root, manifest, CACHE_ROOT / "crops")
    run_parallel_extraction(
        tasks,
        YUNET_ONNX_PATH,
        get_arcface_onnx_path(),
        CACHE_ROOT / "extract_manifest.json",
        args.workers,
    )


if __name__ == "__main__":
    main()
