"""对固定的 300 条视频按全片采样，每条只推理一次。"""

import argparse
import json
from collections import defaultdict
from pathlib import Path

from src.config import OUTPUTS_DIR, ROOT, WEIGHTS
from src.global_detector.defakerone2 import DefakerOne2, load_settings, sha256_file


def main():
    """逐条检查视频内容并推理。缺少单文件摘要时，以已校验的压缩包内对应文件为准。"""
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("root", type=Path)
    args = cli.parse_args()
    rows = json.loads((ROOT / "data/manifests/expanded300.json").read_text(encoding="utf8"))["rows"]
    cfg = load_settings(ROOT / "configs/release.yaml", {})
    net = DefakerOne2(cfg, WEIGHTS / "defakerone2")
    verified = set()
    totals = defaultdict(list)
    OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)
    with (OUTPUTS_DIR / "defaker.jsonl").open("w", encoding="utf8") as f:
        for row in rows:
            path = args.root / row["dataset"] / row["archive_member"]
            expected = row["sha256"]
            if not expected:
                import zipfile, hashlib
                rel = json.loads((ROOT / "data/manifests/expanded300.json").read_text(encoding="utf8"))["releases"][row["dataset"]]
                archive = args.root / rel["archive"]
                if archive not in verified:
                    if sha256_file(archive) != rel["sha256"]:
                        raise ValueError(str(archive))
                    verified.add(archive)
                with zipfile.ZipFile(archive) as z:
                    expected = hashlib.sha256(z.read(row["archive_member"])).hexdigest()
            if sha256_file(path) != expected:
                raise ValueError(f"视频校验失败: {path}")
            score = float(net.predict(path)["score_fake"])
            y = int(row["label"])
            totals[row["dataset"], y].append(score >= cfg.threshold)
            print(json.dumps(dict(sample_id=row["sample_id"], label=y, score=score)), file=f)
    for (dataset, label), alerts in totals.items():
        print(f"{dataset}  label={label}  告警={sum(alerts)}/{len(alerts)}")


if __name__ == "__main__":
    main()
