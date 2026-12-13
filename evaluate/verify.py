"""从存档的预测结果复算指标。只依赖 Python 标准库。"""

import csv
import hashlib
import json
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def read(name):
    return json.loads((ROOT / name).read_text(encoding="utf8"))


def table(name):
    with (ROOT / name).open(encoding="utf8", newline="") as f:
        return list(csv.DictReader(f))


def auc(pairs):
    # 正负样本两两比较，分数相等时各计半分。
    pos = [s for y, s in pairs if y == 1]
    neg = [s for y, s in pairs if y == 0]
    return sum((p > n) + 0.5 * (p == n) for p in pos for n in neg) / (len(pos) * len(neg))


def check_weights():
    for path, digest in read("weights/checksums.json").items():
        assert hashlib.sha256((ROOT / "weights" / path).read_bytes()).hexdigest() == digest, path


def static_scores():
    groups = defaultdict(list)
    for row in table("results/gend/predictions.csv"):
        groups[row["split"]].append((int(row["label"]), float(row["score"])))
    stats = read("results/gend/metrics.json")
    assert set(groups) == {"ffpp_test", "faceshifter_test", "dfd_test10", "celebdf_518"}
    for k, pairs in groups.items():
        value = auc(pairs)
        assert len(pairs) == stats[k]["n"] and abs(value - stats[k]["auroc"]) < 1e-5
        print(f"{k:20} n={len(pairs):3d}   AUROC={value:.2%}")


def localization():
    data = read("data/manifests/spliced.json")
    outputs = read("results/temporal/intervals.json")
    assert len(data["val"]) == 65 and len(data["test"]) == 115
    assert not ({x["base_video_id"] for x in data["val"]} & {x["base_video_id"] for x in data["test"]})
    assert set(outputs) == {x["video_id"] for x in data["test"]}
    candidates = []
    for row in data["test"]:
        vid = row["video_id"]
        a, b = row["t_start"], row["t_end"]
        for pred in outputs[vid]:
            c, d = pred["t_start"], pred["t_end"]
            iou = max(0, min(b, d) - max(a, c)) / (max(b, d) - min(a, c))
            candidates.append((pred["mean_prob"], vid, iou))

    # 每条测试视频只有一段标注，重复命中同一区间只计一次。
    # 存档把置信度保留到四位小数。统计同分段的最早和最晚命中顺序。
    def ranked_ap(order):
        seen = set()
        precision = []
        for rank, (_, vid, iou) in enumerate(
            sorted(candidates, key=lambda x: (-x[0], order * (x[2] >= 0.5))), 1
        ):
            if vid not in seen and iou >= 0.5:
                seen.add(vid)
                precision.append(len(seen) / rank)
        return sum(max(precision[i:]) for i in range(len(precision))) / len(outputs), len(seen)

    ap, n = ranked_ap(0)
    low, high = ranked_ap(1)[0], ranked_ap(-1)[0]
    expected = read("results/temporal/metrics.json")["localization"]["ap_tiou_0_50"]
    print(
        f"混剪定位  存档顺序 AP@0.50={ap:.2%}  同分排序范围 {low:.2%}–{high:.2%}  原记录 {expected}%  至少匹配一段 {n}/{len(outputs)}"
    )
    assert n == 93 and low * 100 - 0.005 <= expected <= high * 100 + 0.005


def panel():
    rows = table("results/pipeline/panel315.csv")
    assert len(rows) == len({r["sha256"] for r in rows}) == 315
    real = sorted(float(r["whole"]) for r in rows if r["label"] == "0")
    assert len(real) == 40
    threshold = (real[-2] + real[-3]) / 2
    counts = defaultdict(int)
    for r in rows:
        score = max(float(r["whole"]), float(r["window_max"] or 0))
        pred = int(score >= threshold or int(r["local_alert"]))
        assert pred == int(r["combined_alert"])
        counts[int(r["label"]), pred] += 1
    tp, fp, fn = counts[1, 1], counts[0, 1], counts[1, 0]
    f1 = 2 * tp / (2 * tp + fp + fn)
    area = auc([(int(r["label"]), float(r["risk"])) for r in rows])
    print(f"历史组合实验  F1={f1:.2%}  误报={fp}/{len(real)}  AUROC={area:.2%}")
    stats = read("results/pipeline/metrics.json")
    assert abs(f1 * 100 - stats["overall_f1_pct"]) < 0.005
    assert abs(area - stats["overall_auroc"]["mean"]) < 1e-5
    assert abs(stats["threshold"] - threshold) < 1e-6


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("校验时请勿使用 -O")
    check_weights()
    static_scores()
    localization()
    panel()
