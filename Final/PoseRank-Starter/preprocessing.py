"""v7 前處理：擷取 MediaPipe 3D 世界座標 (x, y, z) 與關節可見度 (visibility)。"""
import csv
import os
from pathlib import Path

import mediapipe as mp
import numpy as np
from PIL import Image

HERE = Path(__file__).resolve().parent
IMAGES_DIR = HERE / "images"
OUTPUT_CSV = HERE / "features.csv"
IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".webp", ".jfif"}


def create_detector():
    model = Path(os.environ.get("POSE_MODEL", HERE / "pose_landmarker_lite.task"))
    if not model.exists():
        model = HERE.parent.parent / "pose_landmarker_lite.task"
    options = mp.tasks.vision.PoseLandmarkerOptions(
        base_options=mp.tasks.BaseOptions(model_asset_buffer=model.read_bytes()),
        num_poses=1,
    )
    return mp.tasks.vision.PoseLandmarker.create_from_options(options)


def main():
    image_files = sorted(
        p for p in IMAGES_DIR.iterdir()
        if p.is_file() and p.suffix.lower() in IMAGE_EXTS
    )
    total = len(image_files)
    print(f"找到 {total} 張圖片，開始擷取 3D 世界座標與可見度...")

    detector = create_detector()
    header = ["image"]
    for i in range(33):
        header.extend([f"x{i}", f"y{i}", f"z{i}", f"v{i}"])

    rows = []
    detected = 0
    for idx, img_path in enumerate(image_files, start=1):
        try:
            with Image.open(img_path) as img:
                rgb = np.asarray(img.convert("RGB"))
            result = detector.detect(mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb))
            if result.pose_world_landmarks:
                vec = []
                for pt in result.pose_world_landmarks[0]:
                    vis = pt.visibility if pt.visibility is not None else 1.0
                    vec.extend([f"{pt.x:.6f}", f"{pt.y:.6f}", f"{pt.z:.6f}", f"{vis:.4f}"])
                rows.append([img_path.name] + vec)
                detected += 1
            else:
                rows.append([img_path.name, ""])
        except Exception as e:
            print(f"[略過] {img_path.name}: {e}")
            rows.append([img_path.name, ""])

        if idx % 300 == 0 or idx == total:
            print(f"進度：{idx}/{total}（成功偵測 {detected} 張）")

    with open(OUTPUT_CSV, "w", encoding="utf-8-sig", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(header)
        writer.writerows(rows)

    print(f"完成！已寫入 {OUTPUT_CSV.name}（有效骨架 {detected}/{total} 筆）。")


if __name__ == "__main__":
    main()