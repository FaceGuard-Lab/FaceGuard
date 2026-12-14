"""对整幅画面和人脸轨迹分别检测，最后按证据来源汇总。"""

from pathlib import Path

from .config import CLIP_PATH, ROOT, WEIGHTS, get_arcface_onnx_path
from .global_detector.defakerone2 import DefakerOne2, load_settings, sha256_file


def missing_files():
    """仅检查外部模型文件是否存在，返回缺失的相对路径，不加载模型。"""
    paths = [get_arcface_onnx_path(), CLIP_PATH / "config.json", CLIP_PATH / "model.safetensors"]
    paths.extend(
        WEIGHTS / "defakerone2" / "preview" / f
        for f in (
            "model.safetensors",
            "config.json",
            "preprocessor_config.json",
            "processor_config.json",
            "tokenizer.json",
            "tokenizer_config.json",
            "chat_template.jinja",
        )
    )
    return [str(p.relative_to(ROOT)) for p in paths if not p.is_file()]


def summarize(global_alert, tracks, has_ref):
    """区分视频告警与目标人物告警。无有效轨迹且全片未告警时返回证据不足。"""
    valid = [t for t in tracks if not t["state"].startswith("LOW_QUALITY")]
    targets = [t for t in valid if t["state"].startswith("TARGET_")]
    local = any(t["state"] in ("TARGET_FORGERY_ALERT", "NON_TARGET_FORGERY") for t in valid)
    if not has_ref:
        target = "no_reference"
    elif any(t["state"] == "TARGET_FORGERY_ALERT" for t in targets):
        target = "suspected_local_forgery"
    elif targets:
        target = "no_local_alert"
    else:
        target = "not_detected" if valid else "insufficient_evidence"
    status = (
        "suspicious" if global_alert or local else ("no_alert" if valid else "insufficient_evidence")
    )
    return {"video_status": status, "target_status": target, "local_alert": local}


class FaceGuard:
    """统一加载全画面与人脸分支，支持无参考照检测或指定目标人物。"""
    def __init__(self, device=None, weights=WEIGHTS):
        missing = missing_files()
        if missing:
            raise FileNotFoundError("缺少外部模型，请参阅 weights/README.md: " + ", ".join(missing))
        from .local_detector.engine import LocalDetector

        options = {"device": device, "dtype": "float32" if device == "cpu" else None}
        self.settings = load_settings(ROOT / "configs/release.yaml", options)
        self.local = LocalDetector(self.settings.device, weights)
        self.global_model = DefakerOne2(self.settings, WEIGHTS / "defakerone2")

    def analyze(self, video, references=()):
        """分析一条视频和至多三张参考照。即使全画面已告警，也继续运行人脸定位。"""
        video = Path(video)
        if not video.is_file():
            raise FileNotFoundError(video)
        if len(references) > 3:
            raise ValueError("同一人的参考照最多 3 张")
        bank = self.local.references(references)
        score = float(self.global_model.predict(video)["score_fake"])
        # 全片分数高时也继续定位，避免遗漏短时换脸。
        features, meta = self.local.extract_tracks_from_video(video)
        if not meta["total_frames"]:
            raise ValueError("视频未解码出有效帧")
        decisions = self.local.decide_on_tracklets(features, bank)
        tracks = []
        for d in decisions:
            row = d.to_summary_dict()
            row.update(timestamps_s=d.timestamps_sec.tolist(), bboxes_xywh=d.bboxes_xywh.tolist())
            tracks.append(row)
        alert = score >= self.settings.threshold
        result = summarize(alert, tracks, bank is not None)
        if bank is None:
            for t in tracks:
                t["state"] = {"TARGET_REAL": "REAL", "TARGET_FORGERY_ALERT": "FORGERY_ALERT"}.get(
                    t["state"], t["state"]
                )
                t["id_match_prob"] = None
        return {
            **result,
            "video_id": sha256_file(video),
            "metadata": meta,
            "global": {"score": score, "threshold": self.settings.threshold, "alert": alert},
            "tracks": tracks,
        }
