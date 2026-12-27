"""PoseRank 人體姿勢相似搜尋介面（Streamlit）。"""
import tempfile
from pathlib import Path

import streamlit as st
from PIL import Image

from query import get_pose, query

HERE = Path(__file__).resolve().parent
FEATURES_PATH = HERE / "features.csv"
IMAGES_DIR = HERE / "images"

st.set_page_config(page_title="PoseRank 姿勢相似搜尋", layout="wide")
st.title("🧘 PoseRank 人體姿勢相似搜尋")
st.caption("上傳一張人體姿勢照片，系統將透過 MediaPipe 骨架特徵與關節夾角，從 3,622 張圖庫中找出最相似的姿勢。")

# 側邊欄設定
with st.sidebar:
    st.header("搜尋設定")
    top_k = st.slider("顯示前幾張相似結果", min_value=3, max_value=45, value=12, step=3)
    cols_per_row = st.slider("每列顯示張數", min_value=2, max_value=5, value=4)
    st.divider()
    st.markdown("**操作說明**")
    st.markdown("1. 上傳一張包含清晰人體姿勢的照片（JPG / PNG）。\n2. 按下「開始搜尋」按鈕。\n3. 對照左側查詢圖與右側搜尋結果。")

# 檔案上傳區
uploaded_file = st.file_uploader(
    "請選擇要查詢的姿勢照片",
    type=["jpg", "jpeg", "png", "jfif", "webp"],
    help="建議上傳全身清楚、無嚴重遮擋的照片。",
)

if uploaded_file is None:
    st.info("👆 請先從上方選擇一張圖片開始測試。")
else:
    col_left, col_right = st.columns([1, 2.5], gap="large")

    with col_left:
        st.subheader("查詢圖片")
        query_img = Image.open(uploaded_file)
        st.image(query_img)
        search_clicked = st.button("🔍 開始搜尋相似姿勢", type="primary")

    with col_right:
        st.subheader("搜尋結果")
        if search_clicked:
            with st.spinner("正在偵測人體骨架並比對圖庫中..."):
                suffix = Path(uploaded_file.name).suffix or ".jpg"
                with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
                    tmp.write(uploaded_file.getvalue())
                    tmp_path = Path(tmp.name)

                try:
                    pose = get_pose(tmp_path)
                    if not pose:
                        st.error("⚠️ 未偵測到人體姿勢！")
                        st.warning(
                            "可能原因：照片中沒有人、人物太小、光線過暗或身體被嚴重遮擋。\n\n"
                            "👉 請點選上方「Browse files」重新選擇一張全身清楚的照片再試一次。"
                        )
                    else:
                        results = query(tmp_path, FEATURES_PATH)
                        if not results:
                            st.warning("圖庫中找不到相似的姿勢，請嘗試更換其他照片。")
                        else:
                            show_list = results[:top_k]
                            st.success(f"搜尋完成！共找到 {len(results)} 張相似圖片，以下顯示最接近的前 {len(show_list)} 張：")

                            for start in range(0, len(show_list), cols_per_row):
                                row_files = show_list[start : start + cols_per_row]
                                grid_cols = st.columns(cols_per_row)
                                for idx, filename in enumerate(row_files):
                                    img_path = IMAGES_DIR / filename
                                    with grid_cols[idx]:
                                        rank = start + idx + 1
                                        if img_path.exists():
                                            st.image(str(img_path), caption=f"#{rank} {filename}")
                                        else:
                                            st.warning(f"找不到圖片：{filename}")
                finally:
                    if tmp_path.exists():
                        tmp_path.unlink()
        else:
            st.info("請點擊左側「🔍 開始搜尋相似姿勢」按鈕查看結果。")