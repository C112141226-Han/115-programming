"""v9：3D 世界座標 + 可見度加權 + DBA(圖庫增強) + CSLS + α-QE + L1/餘弦雙度量融合。"""
import csv
import os
from functools import lru_cache
from pathlib import Path

import mediapipe as mp
import numpy as np
from PIL import Image

HERE = Path(__file__).resolve().parent

BODY_IDX = [0, 11, 12, 13, 14, 15, 16, 23, 24, 25, 26, 27, 28, 29, 30, 31, 32]
FLIP_ORDER = [0, 2, 1, 4, 3, 6, 5, 8, 7, 10, 9, 12, 11, 14, 13, 16, 15]

ANGLE_TRIPLETS = [
    (1, 3, 5), (2, 4, 6),      # 左/右手肘
    (3, 1, 7), (4, 2, 8),      # 左/右肩膀
    (1, 7, 9), (2, 8, 10),     # 左/右髖關節
    (7, 9, 11), (8, 10, 12),   # 左/右膝蓋
]

BONE_PAIRS = [
    (1, 3), (3, 5),            # 左上臂、左前臂
    (2, 4), (4, 6),            # 右上臂、右前臂
    (7, 9), (9, 11),           # 左大腿、左小腿
    (8, 10), (10, 12),         # 右大腿、右小腿
    (1, 7), (2, 8),            # 左/右側軀幹
    (1, 2), (7, 8),            # 肩線、髖線
]

SPAN_PAIRS = [
    (5, 6), (11, 12), (1, 2), (7, 8),  # 手腕距、腳踝距、肩寬、髖寬
]

K_DBA = 5      # 圖庫端增強鄰居數
ALPHA_DBA = 3  # DBA 權重次方
K_CSLS = 15    # CSLS 局部密度鄰居數
K_QE = 6       # 查詢擴展鄰居數
ALPHA_QE = 3   # QE 權重次方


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


def _l2_unit(arr):
    arr = np.asarray(arr, dtype=np.float32)
    return arr / (np.linalg.norm(arr) + 1e-8)


def _zscore(arr):
    return (arr - arr.mean()) / (arr.std() + 1e-8)


def compute_angles_3d(body, vis):
    angles = []
    for a, b, c in ANGLE_TRIPLETS:
        v1 = body[a] - body[b]
        v2 = body[c] - body[b]
        denom = (np.linalg.norm(v1) * np.linalg.norm(v2)) + 1e-8
        cos_val = np.clip(np.dot(v1, v2) / denom, -1.0, 1.0)
        w = np.sqrt(max(min(vis[a], vis[b], vis[c]), 0.05))
        angles.append((np.arccos(cos_val) / np.pi) * w)
    return _l2_unit(angles) * 0.45


def compute_bone_vectors_3d(body, vis):
    bones = []
    for a, b in BONE_PAIRS:
        vec = body[b] - body[a]
        unit = vec / (np.linalg.norm(vec) + 1e-8)
        w = np.sqrt(max(vis[a] * vis[b], 0.05))
        bones.append(unit * w)
    return _l2_unit(np.concatenate(bones)) * 0.40


def compute_spans_3d(body, vis, scale):
    spans = []
    for a, b in SPAN_PAIRS:
        dist = np.linalg.norm(body[a] - body[b]) / scale
        w = np.sqrt(max(vis[a] * vis[b], 0.05))
        spans.append(dist * w)
    return _l2_unit(spans) * 0.15


def extract_features(vector, flip=False):
    pts = np.asarray(vector, dtype=np.float32).reshape(33, 4)
    coords = pts[:, :3]
    vis = np.clip(pts[:, 3], 0.0, 1.0)

    hip_center = (coords[23] + coords[24]) / 2.0
    body = coords[BODY_IDX] - hip_center
    body_vis = vis[BODY_IDX]

    if flip:
        body = body[FLIP_ORDER].copy()
        body[:, 0] = -body[:, 0]
        body_vis = body_vis[FLIP_ORDER].copy()

    w = np.sqrt(np.clip(body_vis, 0.05, 1.0))
    body_w = body * w[:, None]
    scale = np.linalg.norm(body_w) + 1e-8

    feat = np.concatenate([
        _l2_unit((body_w / scale).flatten()) * 1.0,
        compute_angles_3d(body, body_vis),
        compute_bone_vectors_3d(body, body_vis),
        compute_spans_3d(body, body_vis, scale),
    ])
    return _l2_unit(feat)


def get_pose(image_path):
    with Image.open(image_path) as image:
        rgb = np.asarray(image.convert("RGB"))
    result = detector().detect(mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb))
    if not result.pose_world_landmarks:
        return []
    vector = []
    for pt in result.pose_world_landmarks[0]:
        vis = pt.visibility if pt.visibility is not None else 1.0
        vector.extend([pt.x, pt.y, pt.z, vis])
    return vector


@lru_cache(maxsize=1)
def load_features(feature_path):
    names, v_orig, v_flip = [], [], []
    with open(feature_path, encoding="utf-8-sig", newline="") as file:
        rows = csv.reader(file)
        next(rows)
        for row in rows:
            if len(row) > 1 and row[1]:
                names.append(row[0])
                vec = [float(value) for value in row[1:]]
                v_orig.append(extract_features(vec, flip=False))
                v_flip.append(extract_features(vec, flip=True))

    mat_orig = np.array(v_orig, dtype=np.float32)
    mat_flip = np.array(v_flip, dtype=np.float32)

    # 1. DBA（圖庫端鄰居加權增強，濾除單張 3D 骨架估計雜訊）
    s_oo = mat_orig @ mat_orig.T
    s_of = mat_orig @ mat_flip.T
    use_flip_mat = s_of > s_oo
    sim_raw = np.maximum(s_oo, s_of)
    np.fill_diagonal(sim_raw, -1.0)

    k_dba = min(K_DBA, len(names) - 1)
    top_dba = np.argpartition(-sim_raw, k_dba - 1, axis=1)[:, :k_dba]
    row_idx = np.arange(len(names))[:, None]
    w_dba = (np.maximum(sim_raw[row_idx, top_dba], 0.0) ** ALPHA_DBA) * 0.5
    flip_dba = use_flip_mat[row_idx, top_dba]

    nbr_orig = np.where(flip_dba[:, :, None], mat_flip[top_dba], mat_orig[top_dba])
    nbr_flip = np.where(flip_dba[:, :, None], mat_orig[top_dba], mat_flip[top_dba])

    dba_orig = mat_orig + np.sum(nbr_orig * w_dba[:, :, None], axis=1)
    dba_orig /= (np.linalg.norm(dba_orig, axis=1, keepdims=True) + 1e-8)

    dba_flip = mat_flip + np.sum(nbr_flip * w_dba[:, :, None], axis=1)
    dba_flip /= (np.linalg.norm(dba_flip, axis=1, keepdims=True) + 1e-8)

    # 2. 在 DBA 特徵上預先計算 CSLS 局部密度 r_t
    sim_dba = np.maximum(dba_orig @ dba_orig.T, dba_orig @ dba_flip.T)
    np.fill_diagonal(sim_dba, -1.0)
    k_csls = min(K_CSLS, len(names) - 1)
    r_t = np.partition(sim_dba, -k_csls, axis=1)[:, -k_csls:].mean(axis=1).astype(np.float32)

    return names, mat_orig, dba_orig, dba_flip, r_t


def query(image_path, feature_path):
    target = get_pose(image_path)
    if not target:
        return []

    q_orig = extract_features(target, flip=False)
    q_flip = extract_features(target, flip=True)

    names, mat_orig, dba_orig, dba_flip, r_t = load_features(feature_path)
    if not names:
        return []

    # 第一輪：DBA 特徵餘弦相似度 + CSLS
    s_orig = dba_orig @ q_orig
    s_flip = dba_orig @ q_flip
    use_flip = s_flip > s_orig
    sim1 = np.maximum(s_orig, s_flip)
    csls1 = 2.0 * sim1 - r_t

    # 第二輪：α-QE 查詢擴展
    k_qe = min(K_QE, len(names))
    top_idx = np.argpartition(-csls1, k_qe - 1)[:k_qe]
    weights = np.maximum(sim1[top_idx], 0.0) ** ALPHA_QE

    aligned_for_orig = np.where(use_flip[top_idx, None], dba_flip[top_idx], dba_orig[top_idx])
    aligned_for_flip = np.where(use_flip[top_idx, None], dba_orig[top_idx], dba_flip[top_idx])

    q_exp_orig = _l2_unit(q_orig + np.sum(aligned_for_orig * weights[:, None], axis=0))
    q_exp_flip = _l2_unit(q_flip + np.sum(aligned_for_flip * weights[:, None], axis=0))

    sim2 = np.maximum(dba_orig @ q_exp_orig, dba_orig @ q_exp_flip)
    csls2 = 2.0 * sim2 - r_t

    # 原始 3D 特徵的 L1 曼哈頓距離（抑制單一遮擋關節離群誤差）
    l1_orig = np.sum(np.abs(mat_orig - q_orig), axis=1)
    l1_flip = np.sum(np.abs(mat_orig - q_flip), axis=1)
    l1_sim = -np.minimum(l1_orig, l1_flip)

    # Z-score 標準化後融合
    final_score = 0.30 * _zscore(csls1) + 0.55 * _zscore(csls2) + 0.15 * _zscore(l1_sim)
    nearest = np.argsort(-final_score)[:45]
    return [names[i] for i in nearest]


if __name__ == "__main__":
    import sys
    if len(sys.argv) != 2:
        raise SystemExit("請在 query.py 後面加上查詢圖片的路徑")
    print(query(sys.argv[1], HERE / "features.csv"))