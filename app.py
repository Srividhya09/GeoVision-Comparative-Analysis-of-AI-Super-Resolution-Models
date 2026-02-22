import streamlit as st
import torch
import os
from PIL import Image
import pandas as pd
import matplotlib.pyplot as plt

from utils.models import SRCNN, EDSR, Generator, RCAN
from utils.inference import generate_sr
from utils.metrics import compute_metrics
from utils.visualization import plot_metrics

# --------------------------------------------------
# Page Config
# --------------------------------------------------
st.set_page_config(
    page_title="Super Resolution Comparison",
    page_icon="📊",
    layout="wide"
)

# --------------------------------------------------
# GLOBAL STYLING (APPLIED FROM REFERENCE PROJECT)
# --------------------------------------------------
st.markdown(
    """
    <style>
        /* App background */
        .stApp {
            background-color: #6A1B9A !important;
            color: white !important;
        }

        /* Titles */
        .title-style {
            font-size: 3rem;
            font-weight: bold;
            color: white;
            text-align: center;
            margin-top: -20px;
        }

        .subtitle-style {
            font-size: 1.4rem;
            text-align: center;
            color: white;
            margin-bottom: 20px;
        }
        .quotation {
            text-align: center;
            font-size: 1rem;
            font-style: italic;
            color: white !important;
            margin-top: 10px;
            margin-bottom: 10px;
        }

            [data-testid="stImage"] * {
        color: white !important;
    }


        /* Section headers */
        h2, h3 {
            color: white !important;
        }

        /* Text */
        label, p, span {
            color: white !important;
        }

        /* Buttons */
        .stButton > button {
            background-color: #4CAF50 !important;
            color: white !important;
            font-size: 1rem;
            padding: 10px 20px;
            border-radius: 8px;
            border: none;
        }

        .stButton > button:hover {
            background-color: #45A049 !important;
        }

        /* Download Buttons */
        .stDownloadButton > button {
            background-color: #4CAF50 !important;
            color: white !important;
            font-size: 1rem;
            padding: 8px 16px;
            border-radius: 8px;
            border: none;
        }

        .stDownloadButton > button:hover {
            background-color: #45A049 !important;
        }

        /* DataFrame */
        .stDataFrame {
            background-color: white;
        }

        /* Horizontal line */
        hr {
            border: 1px solid white;
        }

        /* ===== FIX FILE UPLOADER TEXT VISIBILITY ===== */

        /* "Drag and drop files here" text */
        div[data-testid="stFileUploader"] span {
            color: black !important;
            font-weight: 500;
        }

        /* File type hint text (PNG, JPG, etc.) */
        div[data-testid="stFileUploader"] small {
            color: black !important;
        }

        /* Uploaded file name */
        div[data-testid="stFileUploader"] p {
            color: black !important;
        }

    </style>
    """,
    unsafe_allow_html=True
)

# --------------------------------------------------
# Title
# --------------------------------------------------
st.markdown(
    '<div class="title-style">Comparative Analysis of AI-Based Super Resolution Models for Satellite Images</div>',
    unsafe_allow_html=True
)
st.markdown(
    '<div class="quotation">"Comparative analysis of SRCNN, EDSR, SRGAN & RCAN models"</div>',
    unsafe_allow_html=True
)
st.markdown("---")

# --------------------------------------------------
# Session State
# --------------------------------------------------
if "generated_outputs" not in st.session_state:
    st.session_state.generated_outputs = {}

if "metrics_df" not in st.session_state:
    st.session_state.metrics_df = None

# --------------------------------------------------
# Upload
# --------------------------------------------------
st.subheader("📤 Upload Low-Resolution Images")
uploaded_files = st.file_uploader(
    "Upload images",
    type=["png", "jpg", "jpeg"],
    accept_multiple_files=True,
    label_visibility="collapsed"
)

# --------------------------------------------------
# Model Selection
# --------------------------------------------------
st.subheader("✅ Select Models")
models_selected = {
    "SRCNN": st.checkbox("SRCNN"),
    "EDSR": st.checkbox("EDSR"),
    "SRGAN": st.checkbox("SRGAN"),
    "RCAN": st.checkbox("RCAN"),
}

selected_models = [k for k, v in models_selected.items() if v]

# --------------------------------------------------
# Load Models
# --------------------------------------------------
@st.cache_resource
def load_models(model_names):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    models = {}

    if "SRCNN" in model_names:
        m = SRCNN().to(device)
        m.load_state_dict(torch.load("models/srcnn_model.pth", map_location=device))
        m.eval()
        models["SRCNN"] = m

    if "EDSR" in model_names:
        m = EDSR().to(device)
        m.load_state_dict(torch.load("models/edsr_model.pth", map_location=device))
        m.eval()
        models["EDSR"] = m

    if "SRGAN" in model_names:
        m = Generator().to(device)
        m.load_state_dict(torch.load("models/srgan_model.pth", map_location=device))
        m.eval()
        models["SRGAN"] = m

    if "RCAN" in model_names:
        m = RCAN().to(device)
        m.load_state_dict(torch.load("models/rcan_model.pth", map_location=device))
        m.eval()
        models["RCAN"] = m

    return models

# --------------------------------------------------
# Generate Images
# --------------------------------------------------
if st.button("Generate Super-Resolved Images"):

    if not uploaded_files:
        st.warning("Upload at least one image.")
        st.stop()

    if not selected_models:
        st.warning("Select at least one model.")
        st.stop()

    models = load_models(tuple(selected_models))
    st.session_state.generated_outputs.clear()
    os.makedirs("outputs", exist_ok=True)

    for file in uploaded_files:
        lr_img = Image.open(file).convert("RGB")
        st.session_state.generated_outputs[file.name] = {
            "lr": lr_img,
            "sr": {}
        }

        for model_name in selected_models:
            out_dir = f"outputs/{model_name}"
            os.makedirs(out_dir, exist_ok=True)

            out_path = os.path.join(out_dir, file.name)
            generate_sr(models[model_name], lr_img, out_path)

            st.session_state.generated_outputs[file.name]["sr"][model_name] = out_path

# --------------------------------------------------
# Display Images
# --------------------------------------------------
for file_name, data in st.session_state.generated_outputs.items():

    st.subheader("Image Comparison")

    cols = st.columns(len(data["sr"]) + 1, gap="large")

    cols[0].image(
        data["lr"],
        caption="Low-Resolution",
        use_container_width=True
    )

    for idx, (model_name, path) in enumerate(data["sr"].items(), start=1):
        img = Image.open(path)

        cols[idx].image(
            img,
            caption=model_name,
            use_container_width=True
        )

        with open(path, "rb") as f:
            cols[idx].download_button(
                label=f"⬇️ Download {model_name}",
                data=f,
                file_name=file_name,
                mime="image/png",
                key=f"{file_name}_{model_name}"
            )

# --------------------------------------------------
# Metrics Evaluation
# --------------------------------------------------
if st.button("📊 Run Comparative Evaluation"):

    rows = []

    for file_name, data in st.session_state.generated_outputs.items():
        hr = data["lr"].resize((256, 256))

        for model_name, sr_path in data["sr"].items():
            sr = Image.open(sr_path)
            psnr, ssim, mos = compute_metrics(hr, sr)
            rows.append([model_name, psnr, ssim, mos])

    if rows:
        st.session_state.metrics_df = pd.DataFrame(
            rows, columns=["Model", "PSNR", "SSIM", "MOS"]
        )

# --------------------------------------------------
# Show Metrics
# --------------------------------------------------
if st.session_state.metrics_df is not None:
    st.subheader("📈 Evaluation Metrics")
    st.dataframe(st.session_state.metrics_df, use_container_width=True)

# --------------------------------------------------
# Visualization
# --------------------------------------------------
if st.button("📉 Visualize Model Comparison"):

    if st.session_state.metrics_df is None:
        st.warning("Run evaluation first.")
        st.stop()

    df = st.session_state.metrics_df.groupby("Model").mean()

    fig = plot_metrics(df)
    fig.set_size_inches(6, 4)
    st.pyplot(fig)
