"""在标注时段混合同源真假视频帧，使用五帧余弦过渡并编码为 H.264 视频。"""

from __future__ import annotations

import math
import subprocess
from pathlib import Path
from typing import Any

import cv2
import numpy as np

METHODS = ("Deepfakes", "Face2Face", "FaceSwap", "NeuralTextures")


def _cosine_weights(total_len: int, start: int, end: int, fade: int = 5) -> np.ndarray:
    """Return per-frame blend weight w in [0, 1] with 5-frame cosine transitions."""
    w = np.zeros((total_len,), dtype=np.float32)
    w[start : end + 1] = 1.0
    if fade > 1 and (end - start + 1) >= 2 * fade:
        for k in range(fade):
            alpha = 0.5 * (1.0 - math.cos(math.pi * (k + 0.5) / fade))
            w[start + k] = alpha
            w[end - k] = alpha
    return w


def _write_h264(frames_bgr: list[np.ndarray], out_path: Path, fps: float) -> None:
    """将 BGR 帧交给 FFmpeg 编码，先写临时文件，完成后再替换输出文件。"""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    h, w = frames_bgr[0].shape[:2]
    tmp = out_path.with_suffix(".tmp.mp4")
    cmd = [
        "ffmpeg",
        "-hide_banner",
        "-loglevel",
        "error",
        "-y",
        "-f",
        "rawvideo",
        "-pix_fmt",
        "bgr24",
        "-s",
        f"{w}x{h}",
        "-r",
        f"{fps:.3f}",
        "-i",
        "pipe:0",
        "-an",
        "-c:v",
        "libx264",
        "-preset",
        "veryfast",
        "-crf",
        "19",
        "-pix_fmt",
        "yuv420p",
        "-movflags",
        "+faststart",
        str(tmp),
    ]
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE)
    try:
        for fr in frames_bgr:
            proc.stdin.write(np.ascontiguousarray(fr).tobytes())
        proc.stdin.close()
        if proc.wait() != 0:
            raise RuntimeError(f"ffmpeg failed writing {out_path}")
        tmp.replace(out_path)
    finally:
        if proc.stdin and not proc.stdin.closed:
            proc.stdin.close()
        if proc.poll() is None:
            proc.terminate()
            proc.wait()
        tmp.unlink(missing_ok=True)


def _read_all_frames(path: Path) -> tuple[list[np.ndarray], float]:
    """按解码顺序读取 BGR 帧和帧率，缺少帧率时按每秒 30 帧处理。"""
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        raise IOError(f"Cannot open {path}")
    fps = float(cap.get(cv2.CAP_PROP_FPS) or 30.0)
    frames = []
    while True:
        ok, fr = cap.read()
        if not ok:
            break
        frames.append(fr)
    cap.release()
    return frames, fps


def _reconstruct_one_spliced(spec: tuple[dict[str, Any], Path, Path]) -> str:
    """按照清单重建一条混剪视频。若输出已存在则跳过，返回视频编号。"""
    rec, ffpp_root, out_mp4 = spec
    if out_mp4.is_file():
        return rec["video_id"]
    orig_p = (
        ffpp_root / "original_sequences/youtube/c23/videos" / f"{rec['clip_stem'].split('_')[0]}.mp4"
    )
    fake_p = (
        ffpp_root / "manipulated_sequences" / rec["method"] / "c23/videos" / f"{rec['clip_stem']}.mp4"
    )
    orig_frames, fps = _read_all_frames(orig_p)
    fake_frames, _ = _read_all_frames(fake_p)
    n = min(len(orig_frames), len(fake_frames))
    orig_frames, fake_frames = orig_frames[:n], fake_frames[:n]
    s = max(0, int(rec["start_frame"]) - 2)
    e = min(n - 1, int(rec["end_frame"]) + 2)
    weights = _cosine_weights(n, s, e, fade=5)
    out_frames = []
    for idx in range(n):
        w = float(weights[idx])
        if w <= 0.0:
            out_frames.append(orig_frames[idx])
        elif w >= 1.0:
            out_frames.append(fake_frames[idx])
        else:
            out_frames.append(cv2.addWeighted(orig_frames[idx], 1.0 - w, fake_frames[idx], w, 0.0))
    _write_h264(out_frames, out_mp4, fps=fps)
    return rec["video_id"]
