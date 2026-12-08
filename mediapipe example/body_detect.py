from __future__ import annotations

from io import BytesIO
from pathlib import Path
import urllib.request

import cv2
import mediapipe as mp
import numpy as np
from PIL import Image, ImageOps, UnidentifiedImageError
import streamlit as st
from mediapipe.tasks import python
from mediapipe.tasks.python import vision


APP_DIRECTORY = Path(__file__).resolve().parent
MODEL_PATH = APP_DIRECTORY / "pose_landmarker_lite.task"
MODEL_DOWNLOAD_PATH = APP_DIRECTORY / "pose_landmarker_lite.task.download"
MODEL_URL = (
    "https://storage.googleapis.com/mediapipe-models/pose_landmarker/"
    "pose_landmarker_lite/float16/1/pose_landmarker_lite.task"
)
POSE_CONNECTIONS = vision.PoseLandmarksConnections.POSE_LANDMARKS
MIN_LANDMARK_VISIBILITY = 0.5


@st.cache_resource(show_spinner=False)
def create_pose_landmarker(model_path: str) -> vision.PoseLandmarker:
    """載入新版 MediaPipe Tasks 姿勢模型；首次執行時下載模型檔。"""
    model_file = Path(model_path)
    if not model_file.exists():
        try:
            urllib.request.urlretrieve(MODEL_URL, MODEL_DOWNLOAD_PATH)
            MODEL_DOWNLOAD_PATH.replace(model_file)
        finally:
            MODEL_DOWNLOAD_PATH.unlink(missing_ok=True)

    options = vision.PoseLandmarkerOptions(
        base_options=python.BaseOptions(model_asset_path=str(model_file)),
        running_mode=vision.RunningMode.IMAGE,
        num_poses=4,
        min_pose_detection_confidence=0.5,
        min_pose_presence_confidence=0.5,
        min_tracking_confidence=0.5,
    )
    return vision.PoseLandmarker.create_from_options(options)


def draw_pose_landmarks(
    rgb_image: np.ndarray,
    poses: list,
) -> np.ndarray:
    """將偵測到的姿勢連線與 landmarks 疊加到 RGB 圖片。"""
    annotated_image = rgb_image.copy()
    image_height, image_width = annotated_image.shape[:2]

    for pose_landmarks in poses:
        points = []
        for landmark in pose_landmarks:
            visibility = getattr(landmark, "visibility", None)
            if visibility is not None and visibility < MIN_LANDMARK_VISIBILITY:
                points.append(None)
                continue

            x = int(round(landmark.x * (image_width - 1)))
            y = int(round(landmark.y * (image_height - 1)))
            x = max(0, min(x, image_width - 1))
            y = max(0, min(y, image_height - 1))
            points.append((x, y))

        for connection in POSE_CONNECTIONS:
            start = points[connection.start]
            end = points[connection.end]
            if start is not None and end is not None:
                cv2.line(
                    annotated_image,
                    start,
                    end,
                    color=(40, 220, 80),
                    thickness=3,
                    lineType=cv2.LINE_AA,
                )

        for point in points:
            if point is not None:
                cv2.circle(annotated_image, point, 6, (20, 20, 20), -1, cv2.LINE_AA)
                cv2.circle(annotated_image, point, 4, (255, 80, 40), -1, cv2.LINE_AA)

    return annotated_image


st.set_page_config(page_title="MediaPipe 人體骨架偵測", layout="wide")
st.title("MediaPipe 人體骨架偵測")
st.write("載入一張圖片，MediaPipe 會偵測最多四個人體姿勢並繪製骨架。")

uploaded_file = st.file_uploader(
    "載入圖片",
    type=["jpg", "jpeg", "png"],
    accept_multiple_files=False,
    help="按下按鈕後，從電腦選擇一張 JPG 或 PNG 圖片。",
)

st.markdown("### 圖片展示")
left_column, right_column = st.columns(2, gap="large")
left_column.subheader("原始圖片")
right_column.subheader("人體骨架偵測結果")

if uploaded_file is None:
    left_column.info("請使用上方「載入圖片」按鈕選擇圖片。")
    right_column.info("偵測後的骨架疊圖會顯示在這裡。")
else:
    try:
        with Image.open(BytesIO(uploaded_file.getvalue())) as source_image:
            original_image = ImageOps.exif_transpose(source_image).convert("RGB")
    except (UnidentifiedImageError, OSError, ValueError) as error:
        st.error(f"無法讀取這張圖片：{error}")
        st.stop()

    rgb_image = np.asarray(original_image)
    mp_image = mp.Image(
        image_format=mp.ImageFormat.SRGB,
        data=np.ascontiguousarray(rgb_image),
    )

    try:
        with st.spinner("正在載入人體模型並偵測骨架……"):
            pose_landmarker = create_pose_landmarker(str(MODEL_PATH))
            detection_result = pose_landmarker.detect(mp_image)
    except Exception as error:
        st.error(f"人體模型載入或偵測失敗：{error}")
        st.stop()

    annotated_image = draw_pose_landmarks(
        rgb_image,
        detection_result.pose_landmarks,
    )

    left_column.image(
        original_image,
        caption="使用者載入的圖片",
        use_container_width=True,
    )
    right_column.image(
        annotated_image,
        caption="MediaPipe 人體骨架疊圖",
        use_container_width=True,
    )

    if not detection_result.pose_landmarks:
        st.warning("沒有偵測到人體姿勢；右側目前顯示原始圖片。")
