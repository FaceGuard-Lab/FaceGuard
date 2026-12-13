"""参考照片采用五点相似变换，输出 ArcFace 所需的 112 × 112 RGB 图像。"""

import numpy as np
from PIL import Image

from .align import ARCFACE_112_DST as ARCFACE_DST_5PTS


def align_face_112(img: Image.Image, kps5: np.ndarray) -> Image.Image:
    """5-point similarity alignment to canonical 112x112 ArcFace template."""
    A, rhs = [], []
    for (dx, dy), (sx, sy) in zip(ARCFACE_DST_5PTS, kps5):
        A.append([dx, -dy, 1.0, 0.0])
        rhs.append(float(sx))
        A.append([dy, dx, 0.0, 1.0])
        rhs.append(float(sy))
    a, b, tx, ty = np.linalg.lstsq(
        np.array(A, dtype=np.float64), np.array(rhs, dtype=np.float64), rcond=None
    )[0]
    return img.convert("RGB").transform(
        (112, 112),
        Image.Transform.AFFINE,
        (float(a), float(-b), float(tx), float(b), float(a), float(ty)),
        resample=Image.Resampling.BILINEAR,
    )
