"""在有视频级标签的独立清单上评估双分支入口，保留拒判样本。"""

import argparse
import json
from collections import Counter
from pathlib import Path

from src.config import OUTPUTS_DIR, WEIGHTS
from src.pipeline import FaceGuard


def main():
    """读取 JSONL 清单，按真实标签统计各类判定，保留错误记录并检查重复视频。"""
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("manifest", type=Path, help="JSONL，每行包含 video、label 及可选 references")
    p.add_argument("--weights", type=Path, default=WEIGHTS)
    p.add_argument("--device", choices=["cpu", "cuda:0"])
    args = p.parse_args()
    model = FaceGuard(args.device, args.weights)
    root = args.manifest.parent
    counts = Counter()
    seen = set()
    OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)
    with (OUTPUTS_DIR / "pipeline.jsonl").open("w", encoding="utf8") as f:
        for line in args.manifest.read_text(encoding="utf8").splitlines():
            if not line.strip():
                continue
            sample = json.loads(line)
            y = sample["label"]
            if y not in (0, 1):
                raise ValueError("label 只能取 0 或 1")
            try:
                result = model.analyze(
                    root / sample["video"], [root / v for v in sample.get("references", [])]
                )
            except (ValueError, OSError, RuntimeError) as e:
                result = {"video_status": "error", "error": str(e)}
            if "video_id" in result:
                if result["video_id"] in seen:
                    raise ValueError("视频重复: " + sample["video"])
                seen.add(result["video_id"])
            counts[y, result["video_status"]] += 1
            print(
                json.dumps({"video": sample["video"], "label": y, **result}, ensure_ascii=False), file=f
            )
    for y in (0, 1):
        n = sum(v for (label, _), v in counts.items() if label == y)
        print(
            f"label={y}  总数={n}  告警={counts[y, 'suspicious']}  未告警={counts[y, 'no_alert']}  证据不足={counts[y, 'insufficient_evidence']}  失败={counts[y, 'error']}"
        )


if __name__ == "__main__":
    main()
