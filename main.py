"""单视频推理，默认将结果写到标准输出。"""

import argparse
import json
from pathlib import Path

from src.config import WEIGHTS
from src.pipeline import FaceGuard, missing_files


def main():
    """解析输入、参考照和设备参数。检查模式仅报告外部权重文件是否齐备。"""
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("video", nargs="?", type=Path)
    cli.add_argument("--reference", action="append", default=[], type=Path)
    cli.add_argument("--device", choices=["cpu", "cuda:0"])
    cli.add_argument("--weights", type=Path, default=WEIGHTS, help="GenD、BiGRU 与校准参数目录")
    cli.add_argument("--output", type=Path)
    cli.add_argument("--check", action="store_true", help="检查外部权重文件是否齐备")
    a = cli.parse_args()
    if a.check:
        missing = missing_files()
        print("缺少外部文件，详见 weights/README.md" if missing else "外部模型文件齐备")
        for path in missing:
            print(path)
        return int(bool(missing))
    if not a.video:
        cli.error("请指定视频路径")
    try:
        report = FaceGuard(a.device, a.weights).analyze(a.video, a.reference)
    except (ValueError, OSError, RuntimeError) as e:
        cli.error(str(e))
    s = json.dumps(report, indent=2, ensure_ascii=False, allow_nan=False)
    if a.output:
        a.output.parent.mkdir(parents=True, exist_ok=True)
        a.output.write_text(s, encoding="utf8")
    else:
        print(s)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
