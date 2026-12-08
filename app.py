"""Green DL demo - Streamlit app.

Run locally:   streamlit run app.py
Tabs
  1. Classify      - predict CIFAR-10 classes with any compressed model variant
  2. Footprint     - Module A / B results (energy, CO2, accuracy trade-offs)
  3. Calculator    - estimate yearly serving emissions for a variant and electricity grid
"""
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st
from PIL import Image

try:                                   # lightweight runtime used for deployment
    from ai_edge_litert.interpreter import Interpreter
except ImportError:                    # local fallback: full TensorFlow
    import tensorflow as tf
    Interpreter = tf.lite.Interpreter

ROOT = Path(__file__).parent
TFLITE = ROOT / "models" / "tflite"
RES = ROOT / "results"
FIG = ROOT / "figures"
SAMPLES = ROOT / "samples"
CLASSES = ["airplane", "automobile", "bird", "cat", "deer", "dog", "frog", "horse", "ship", "truck"]

st.set_page_config(page_title="Green DL - sustainable model explorer", layout="wide")


@st.cache_data
def load_tables():
    v = pd.read_csv(RES / "table_module_b_variants.csv")
    a = pd.read_csv(RES / "table_module_a.csv")
    p = pd.read_csv(RES / "table_module_b_pruning.csv")
    grids = pd.read_csv(RES / "grid_intensity.csv")
    return v, a, p, grids


@st.cache_resource
def load_interpreter(path):
    itp = Interpreter(model_path=str(path))
    itp.allocate_tensors()
    return itp


def predict(itp, img):
    inp, out = itp.get_input_details()[0], itp.get_output_details()[0]
    x = img[None].astype(np.float32) / 255.0
    if inp["dtype"] == np.uint8:
        s, z = inp["quantization"]
        x = np.clip(np.round(x / s + z), 0, 255).astype(np.uint8)
    t0 = time.perf_counter()
    itp.set_tensor(inp["index"], x)
    itp.invoke()
    ms = (time.perf_counter() - t0) * 1000
    y = itp.get_tensor(out["index"])[0]
    if out["dtype"] == np.uint8:
        s, z = out["quantization"]
        y = (y.astype(np.float32) - z) * s
    return y, ms


variants, tab_a, tab_p, grids = load_tables()
tfl = variants[variants["format"] == "tflite"].copy()
tfl["file"] = tfl["variant"].str.replace(" | tflite-", "_", regex=False) + ".tflite"
tfl = tfl[tfl["file"].map(lambda f: (TFLITE / f).exists())]

st.title("Green Deep Learning: accuracy vs. energy explorer")
st.caption("CIFAR-10 image classifiers trained and compressed with energy and carbon tracked by CodeCarbon.")

tab1, tab2, tab3 = st.tabs(["Classify an image", "Footprint dashboard", "Carbon calculator"])

with tab1:
    c1, c2 = st.columns([1, 1])
    with c1:
        choice = st.selectbox("Model variant", tfl["variant"].tolist(),
                              index=int(np.argmax(tfl["variant"].str.contains("baseline_cnn \\| tflite-int8"))))
        row = tfl[tfl["variant"] == choice].iloc[0]
        m1, m2, m3 = st.columns(3)
        m1.metric("Test accuracy", f"{row.test_acc:.1%}")
        m2.metric("Model size", f"{row.size_mb * 1000:.0f} KB")
        m3.metric("Energy / 1k images", f"{row.energy_wh_per_1k * 1000:.2f} mWh")

        src = st.radio("Image source", ["Sample from CIFAR-10 test set", "Upload your own"], horizontal=True)
        img = None
        if src.startswith("Sample"):
            files = sorted(SAMPLES.glob("*.png"))
            names = [f.stem for f in files]
            pick = st.select_slider("Sample", options=names, value=names[min(3, len(names) - 1)])
            img = Image.open(SAMPLES / f"{pick}.png").convert("RGB")
        else:
            up = st.file_uploader("Image (any size, resized to 32x32)", type=["png", "jpg", "jpeg"])
            if up:
                img = Image.open(up).convert("RGB")
    with c2:
        if img is not None:
            st.image(img.resize((160, 160), Image.NEAREST), caption="Input (shown enlarged)")
            probs, ms = predict(load_interpreter(TFLITE / row.file), np.asarray(img.resize((32, 32))))
            top = np.argsort(probs)[::-1][:3]
            st.subheader(f"Prediction: {CLASSES[top[0]]}")
            st.dataframe(pd.DataFrame({"class": [CLASSES[i] for i in top],
                                       "probability": [f"{probs[i]:.1%}" for i in top]}),
                         hide_index=True)
            st.caption(f"Single-image latency on this server: {ms:.2f} ms")

with tab2:
    st.subheader("Module A - training footprint")
    st.dataframe(tab_a[["model", "params", "macs_m", "epochs", "test_acc", "energy_wh", "co2_g",
                        "acc_per_wh", "train_time_s"]].round(3), hide_index=True)
    st.image(str(FIG / "fig_accuracy_vs_energy.png"), width=760)
    st.image(str(FIG / "fig_training_footprint.png"), width=760)
    st.subheader("Module B - compression trade-offs")
    st.dataframe(tab_p.round(4), hide_index=True)
    st.image(str(FIG / "fig_pruning.png"), width=760)
    st.image(str(FIG / "fig_quantization.png"), width=760)
    st.image(str(FIG / "fig_pareto.png"), width=760)
    st.dataframe(variants[["variant", "test_acc", "size_mb", "latency_ms_per_img", "energy_wh_per_1k",
                           "compression_x", "acc_drop_pts", "pareto_energy"]].round(4), hide_index=True)

with tab3:
    st.subheader("Yearly serving footprint")
    c1, c2, c3 = st.columns(3)
    var = c1.selectbox("Variant", variants["variant"].tolist(), key="calc_var")
    country = c2.selectbox("Electricity grid", grids["country"].tolist(),
                           index=int(np.argmax(grids["iso"] == "OMN")))
    per_day = c3.number_input("Predictions per day", 1_000, 1_000_000_000, 1_000_000, step=100_000)
    r = variants[variants["variant"] == var].iloc[0]
    g = grids[grids["country"] == country].iloc[0]
    kwh = r.energy_wh_per_1k / 1000 * per_day / 1000 * 365
    k1, k2, k3 = st.columns(3)
    k1.metric("Energy per year", f"{kwh:,.1f} kWh")
    k2.metric("Emissions per year", f"{kwh * g.g_per_kwh / 1000:,.1f} kg CO2e")
    k3.metric("Grid carbon intensity", f"{g.g_per_kwh:.0f} g/kWh")
    st.caption("Energy per prediction was measured on an Intel i5-10400F CPU with CodeCarbon; "
               "real servers differ, so treat these as relative estimates.")
