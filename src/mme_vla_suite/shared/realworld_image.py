"""真机相机帧 → 256×256 方图。离线转换和在线推理共用；256→224 沿用各自现有的缩放，不归这里管。"""

from __future__ import annotations

import cv2
import numpy as np

RAW_SHAPE = (720, 1280, 3)
CROP_X0 = 280          # 只切左右各 280 像素，上下不动
CROP_SIZE = 720
OUT_SIZE = 256


def crop_resize_256(frame: np.ndarray) -> np.ndarray:
    """720×1280×3 的 RGB u8 → 裁中间 720×720 → 256×256 u8。两路相机同一个框、同一种插值。"""
    if not isinstance(frame, np.ndarray) or frame.shape != RAW_SHAPE or frame.dtype != np.uint8:
        raise ValueError(f"真机图像须为 {RAW_SHAPE} 的 uint8 RGB，收到 "
                         f"{getattr(frame, 'shape', type(frame))} {getattr(frame, 'dtype', '')}")
    square = frame[:, CROP_X0:CROP_X0 + CROP_SIZE]
    return cv2.resize(square, (OUT_SIZE, OUT_SIZE), interpolation=cv2.INTER_AREA)
