# -*- coding: utf-8 -*-
"""
基于 PyTorch 的岩石图像智能识别系统 —— Streamlit 网页端
启动方式：
    streamlit run app.py
"""
import os
import json

import streamlit as st
import torch
from PIL import Image

from dataset import build_transforms, CLASSES
from model import build_model

MODEL_PATH = os.environ.get("ROCK_MODEL_PATH", "models/rock_resnet18.pth")
METRICS_PATH = "outputs/metrics.json"
CM_PATH = "outputs/confusion_matrix.png"
CURVE_PATH = "outputs/training_curve.png"

st.set_page_config(page_title="岩石图像智能识别系统", page_icon="🪨", layout="wide")


@st.cache_resource(show_spinner=False)
def load_model(path):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ckpt = torch.load(path, map_location=device, weights_only=False)
    classes = ckpt.get("classes", CLASSES)
    model = build_model(len(classes), pretrained=False).to(device)
    model.load_state_dict(ckpt["model_state"])
    model.eval()
    return model, classes, ckpt.get("image_size", 224), device


def predict(model, classes, image, image_size, device, topk=3):
    tf = build_transforms(False, image_size)
    x = tf(image.convert("RGB")).unsqueeze(0).to(device)
    with torch.no_grad():
        probs = torch.softmax(model(x), dim=1)[0].cpu().tolist()
    return sorted(zip(classes, probs), key=lambda p: p[1], reverse=True)[:topk]


def load_metrics():
    if os.path.exists(METRICS_PATH):
        with open(METRICS_PATH, "r", encoding="utf-8") as f:
            return json.load(f)
    return None


def main():
    st.title("🪨 基于 PyTorch 的岩石图像智能识别系统")
    st.caption("ResNet18 迁移学习 · 6 类常见岩石 · 上传图片即可获得识别结果与置信度")

    if not os.path.exists(MODEL_PATH):
        st.error(f"未找到模型文件：{MODEL_PATH}，请先运行 train.py 训练模型。")
        return

    model, classes, image_size, device = load_model(MODEL_PATH)
    metrics = load_metrics()

    with st.sidebar:
        st.header("系统信息")
        st.write(f"**模型**：ResNet18（迁移学习）")
        st.write(f"**运行设备**：{str(device).upper()}")
        st.write(f"**识别类别**（{len(classes)} 类）：" + "、".join(classes))
        if metrics:
            st.metric("测试集准确率", f"{metrics['accuracy'] * 100:.2f}%")
            st.metric("宏平均 F1", f"{metrics['macro_f1'] * 100:.2f}%")
        st.divider()
        st.caption("使用说明：上传岩石照片（jpg/png），系统自动输出岩石类别及置信度。")

    tab1, tab2, tab3 = st.tabs(["🔍 单张识别", "🗂 批量识别", "📊 模型信息"])

    with tab1:
        col1, col2 = st.columns([1, 1])
        with col1:
            uploaded = st.file_uploader(
                "上传岩石图片", type=["jpg", "jpeg", "png", "bmp", "webp"],
                key="single")
            camera = st.camera_input("或使用摄像头拍照", key="cam")
            img_file = camera if camera is not None else uploaded
            if img_file is not None:
                image = Image.open(img_file)
                st.image(image, caption="待识别图像", use_container_width=True)
        with col2:
            if img_file is not None:
                pairs = predict(model, classes, image, image_size, device)
                top_name, top_prob = pairs[0]
                st.success(f"### 识别结果：{top_name}")
                st.metric("置信度", f"{top_prob * 100:.2f}%")
                st.write("**Top-3 预测：**")
                for name, p in pairs:
                    st.progress(min(max(p, 0.0), 1.0), text=f"{name}：{p * 100:.2f}%")
            else:
                st.info("请在左侧上传岩石图片，或使用摄像头拍照。")

    with tab2:
        files = st.file_uploader(
            "批量上传岩石图片（可多选）", type=["jpg", "jpeg", "png", "bmp", "webp"],
            accept_multiple_files=True, key="batch")
        if files:
            rows = []
            for f in files:
                im = Image.open(f)
                pairs = predict(model, classes, im, image_size, device)
                rows.append({
                    "文件名": f.name,
                    "预测类别": pairs[0][0],
                    "置信度": f"{pairs[0][1] * 100:.2f}%",
                    "第二候选": f"{pairs[1][0]}（{pairs[1][1] * 100:.2f}%）" if len(pairs) > 1 else "-",
                })
            st.dataframe(rows, use_container_width=True)
            st.download_button(
                "下载识别结果 (JSON)",
                data=json.dumps(rows, ensure_ascii=False, indent=2).encode("utf-8"),
                file_name="rock_recognition_results.json",
                mime="application/json")

    with tab3:
        if metrics:
            c1, c2, c3, c4 = st.columns(4)
            c1.metric("测试集准确率", f"{metrics['accuracy'] * 100:.2f}%")
            c2.metric("宏平均 Precision", f"{metrics['macro_precision'] * 100:.2f}%")
            c3.metric("宏平均 Recall", f"{metrics['macro_recall'] * 100:.2f}%")
            c4.metric("宏平均 F1", f"{metrics['macro_f1'] * 100:.2f}%")
        if os.path.exists(CURVE_PATH):
            st.subheader("训练过程曲线")
            st.image(CURVE_PATH, use_container_width=True)
        if os.path.exists(CM_PATH):
            st.subheader("测试集混淆矩阵")
            st.image(CM_PATH, use_container_width=True)


if __name__ == "__main__":
    main()
