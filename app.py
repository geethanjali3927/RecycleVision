"""RecycleVision Streamlit dashboard."""

from pathlib import Path

import pandas as pd
import streamlit as st

from src.pipeline import RecycleVisionPipeline
from src.preprocessing import load_image, draw_detections


st.set_page_config(page_title="RecycleVision", page_icon="♻", layout="wide")
st.title("RecycleVision – Intelligent Waste Sorting")

with st.sidebar:
    st.header("Model Settings")
    framework_label = st.selectbox(
        "Classification backend",
        ["PyTorch EfficientNet", "TensorFlow EfficientNet"],
    )
    framework = "pytorch" if framework_label.startswith("PyTorch") else "tensorflow"
    hazardous_threshold = st.slider("Hazardous confidence", 0.0, 1.0, 0.40, 0.01)
    general_threshold = st.slider("Organic/Recyclable confidence", 0.0, 1.0, 0.65, 0.01)
    detector_threshold = st.slider("YOLO detection confidence", 0.05, 0.95, 0.25, 0.05)
    detector_path = st.text_input("YOLO checkpoint", "yolov8n.pt")
    classifier_path = st.text_input("EfficientNet checkpoint", "")
    sample_files = sorted([
        str(path) for root in (Path("data"),)
        for path in root.rglob("*")
        if path.suffix.lower() in {".jpg", ".jpeg", ".png", ".webp"}
    ])
    sample_choice = st.selectbox("Sample test image", ["Upload my own"] + sample_files)


@st.cache_resource
def load_pipeline(framework, detector_path, classifier_path, detector_threshold,
                  hazardous_threshold, general_threshold):
    return RecycleVisionPipeline(
        config_path="configs/waste_config.yaml",
        detector_path=detector_path,
        classifier_path=classifier_path or None,
        framework=framework,
        detector_threshold=detector_threshold,
        hazardous_threshold=hazardous_threshold,
        general_threshold=general_threshold,
    )


uploaded = st.file_uploader("Upload waste image", type=["jpg", "jpeg", "png", "webp"])
source = uploaded if uploaded is not None else (
    sample_choice if sample_choice != "Upload my own" else None
)

if source:
    try:
        image_rgb = load_image(source)
    except ValueError as exc:
        st.error(str(exc))
        st.stop()

    with st.spinner("Loading models and running triage..."):
        pipeline = load_pipeline(
            framework, detector_path, classifier_path or "", detector_threshold,
            hazardous_threshold, general_threshold,
        )
        result = pipeline.predict(image_rgb)

    items = result["items"]
    annotated = draw_detections(image_rgb, items, pipeline.config)
    original_col, annotated_col = st.columns(2)
    with original_col:
        st.subheader("Original")
        st.image(image_rgb, channels="RGB", use_container_width=True)
    with annotated_col:
        st.subheader("OpenCV Annotation")
        st.image(annotated, channels="BGR", use_container_width=True)

    kpi1, kpi2, kpi3, kpi4 = st.columns(4)
    kpi1.metric("Total Items Detected", len(items))
    kpi2.metric("Hazardous Alerts",
                sum(item["stream"] == "Hazardous" for item in items))
    kpi3.metric("Contamination Warnings",
                sum(item["warning"] for item in items))
    kpi4.metric("Inference Latency", f"{result['latency_ms']:.1f} ms")

    st.subheader("Item Breakdown")
    for index, item in enumerate(items, start=1):
        category = item["category"].replace("_", " ").title()
        with st.expander(f"{index}. {category} — {item['confidence']:.1%}", expanded=index == 1):
            stream = item["stream"]
            badge_color = {"Hazardous": "red", "Organic": "green",
                           "Recyclable": "blue", "Uncertain": "orange"}.get(stream, "gray")
            st.markdown(f":{badge_color}[**{stream}**]")
            st.progress(min(max(item["confidence"], 0.0), 1.0),
                        text=f"Confidence: {item['confidence']:.1%}")
            if item["warning"]:
                st.warning(item["contamination_warning"])
            st.write("Top 3 predictions")
            rows = [{"Category": cls.replace("_", " ").title(), "Probability": prob}
                    for cls, prob in item["top3"]]
            st.dataframe(pd.DataFrame(rows), hide_index=True, use_container_width=True)
            st.write("Disposal recommendations")
            for step in item["disposal_instructions"]:
                st.write(f"- {step}")
else:
    st.info("Upload an image or choose a sample image to start sorting.")
