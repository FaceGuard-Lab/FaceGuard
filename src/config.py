"""所有路径均相对于项目根目录，训练产物与提交时的权重分开保存。"""

import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
WEIGHTS = ROOT / "weights"
CACHE_ROOT = Path(os.getenv("FACEGUARD_CACHE_DIR", ROOT / "work"))
OUTPUTS_DIR = CACHE_ROOT / "runs"
TRACK_TEMPO_MODELS_DIR = OUTPUTS_DIR
CALIBRATION_PARAMS_PATH = OUTPUTS_DIR / "calibration_params_l14.json"
YUNET_ONNX_PATH = WEIGHTS / "face_detection_yunet_2023mar.onnx"
CLIP_PATH = WEIGHTS / "clip-vit-large-patch14"


def get_cache_root():
    """返回本次运行存放预处理数据和训练产物的工作目录。"""
    return CACHE_ROOT


def get_arcface_onnx_path():
    """返回 ArcFace 身份模型的本地路径。"""
    return WEIGHTS / "w600k_r50.onnx"


YUNET_DEFAULT_SCORE_THRESHOLD = 0.85
YUNET_DEFAULT_NMS_THRESHOLD = 0.30
ABSTAIN_MIN_SIDE_PX = 48.0
DEFAULT_TARGET_INFER_FPS = 8.0
DEFAULT_MIN_DURATION_SEC = 0.5
DEFAULT_MERGE_GAP_SEC = 0.3
REFERENCE_DROPOUT_PROB = 0.50

# CLIP image normalization constants
CLIP_MEAN = (0.48145466, 0.4578275, 0.40821073)
CLIP_STD = (0.26862954, 0.26130258, 0.27577711)
