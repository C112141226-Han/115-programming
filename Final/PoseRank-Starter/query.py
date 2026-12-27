"""v3：17 個核心關節正規化座標 + 8 大關節夾角特徵 + 左右鏡像翻轉比對。"""
import csv
import os
from functools import lru_cache
from pathlib import Path

import mediapipe as mp
import numpy as np
from PIL import Image

HERE = Path(__file__).resolve().parent

# 17 個核心身體關節
BODY_IDX = [0, 11, 12, 13, 14, 15, 16, 23, 24, 25, 26, 27, 28, 29, 30, 31, 32]
FLIP_ORDER = [0, 2, 1, 4, 3, 6, 5, 8, 7, 10, 9, 12, 11, 14, 13, 16, 15]

# 8 個主要關節夾角 (起點, 頂點, 終點)，使用在 BODY_IDX 中的索引
# 0:鼻, 1:左肩, 2:右肩, 3:左肘, 4:右肘, 5:左腕, 6:右腕, 7:左髖, 8:右髖, 9:左膝, 10:右膝, 11:左踝, 12:右踝
ANGLE_TRIPLETS = [
    (1, 3, 5),   # 左手肘
    (2, 4, 6),   # 右手肘
    (3, 1, 7),   # 左肩膀
    (4, 2, 8),   # 右肩膀
    (1, 7, 9),   # 左髖關節
    (2, 8, 10),  # 右髖關節
    (7, 9, 11),  # 左膝蓋
    (8, 10, 12), # 右膝蓋
]


@lru_cache(maxsize=1)
def detector():
    model = Path(os.environ.get("POSE_MODEL", HERE / "pose_landmarker_lite.task"))
    if not model.exists():
        model = HERE.parent.parent / "pose_landmarker_lite.task"
    options = mp.tasks.vision.PoseLandmarkerOptions(
        base_options=mp.tasks.BaseOptions(model_asset_buffer=model.read_bytes()),
        num_poses=1,
    )
    return mp.tasks.vision.PoseLandmarker.create_from_options(options)


def compute_angles(body):
    """計算 8 個主要關節的夾角（以弧度表示並縮放權重）。"""
    angles = []
    for a, b, c in ANGLE_TRIPLETS:
        v1 = body[a] - body[b]
        v2 = body[c] - body[b]
        denom = (np.linalg.norm(v1) * np.linalg.norm(v2)) + 1e-8
        cos_val = np.clip(np.dot(v1, v2) / denom, -1.0, 1.0)
        angles.append(np.arccos(cos_val) / np.pi)  # 正規化到 [0, 1]
    return np.array(angles, dtype=np.float32) * 0.35


def extract_features(vector, flip=False):
    """結合 17 點正規化座標與 8 個關節夾角，支援左右鏡像翻轉。"""
    pts = np.asarray(vector, dtype=np.float32).reshape(33, 2)
    hip_center = (pts[23] + pts[24]) / 2.0
    body = pts[BODY_IDX] - hip_center
    if flip:
        body = body[FLIP_ORDER].copy()
        body[:, 0] = -body[:, 0]

    scale = np.linalg.norm(body) + 1e-8
    body_norm = body / scale
    angles = compute_angles(body_norm)
    return np.concatenate([body_norm.flatten(), angles])


def get_pose(image_path):
    with Image.open(image_path) as image:
        rgb = np.asarray(image.convert("RGB"))
    result = detector().detect(mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb))
    if not result.pose_landmarks:
        return []

    vector = []
    for point in result.pose_landmarks[0]:
        vector.extend([point.x, point.y])
    return vector


@lru_cache(maxsize=1)
def load_features(feature_path):
    names, vectors = [], []
    with open(feature_path, encoding="utf-8-sig", newline="") as file:
        rows = csv.reader(file)
        next(rows)
        for row in rows:
            if row[1]:
                names.append(row[0])
                vec = [float(value) for value in row[1:]]
                vectors.append(extract_features(vec, flip=False))
    return names, np.array(vectors, dtype=np.float32)


def query(image_path, feature_path):
    target = get_pose(image_path)
    if not target:
        return []

    target_orig = extract_features(target, flip=False)
    target_flip = extract_features(target, flip=True)

    names, vectors = load_features(feature_path)
    if not names:
        return []

    dist_orig = np.linalg.norm(vectors - target_orig, axis=1)
    dist_flip = np.linalg.norm(vectors - target_flip, axis=1)
    distances = np.minimum(dist_orig, dist_flip)

    nearest = np.argsort(distances)[:45]
    return [names[i] for i in nearest]


if __name__ == "__main__":
    import sys
    if len(sys.argv) != 2:
        raise SystemExit("請在 query.py 後面加上查詢圖片的路徑")
    print(query(sys.argv[1], HERE / "features.csv"))