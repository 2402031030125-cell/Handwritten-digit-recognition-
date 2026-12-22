"""Streamlit app: draw, upload or sample a handwritten digit and let the CNN recognise it."""
import base64
import io
import json

import pandas as pd
import streamlit as st
from PIL import Image
from tensorflow import keras

from utils import load_splits, preprocess

st.set_page_config(page_title="Handwritten Digit Recognition", page_icon="✍️", layout="centered")


@st.cache_resource
def load_model():
    return keras.models.load_model("digit_cnn.keras")


@st.cache_data
def load_test_set():
    return load_splits()[2]


draw_pad = st.components.v2.component(
    "draw_pad",
    html="""<canvas width="280" height="280"></canvas><br>
<button id="predict">Predict</button> <button id="clear">Clear</button>""",
    css="""canvas{background:#000;border-radius:8px;touch-action:none;cursor:crosshair}
button{margin-top:8px;padding:6px 18px;border-radius:6px;border:1px solid #999;cursor:pointer}""",
    js="""export default function({parentElement, setTriggerValue}) {
  const c = parentElement.querySelector("canvas"), g = c.getContext("2d");
  g.strokeStyle = "#fff"; g.lineWidth = 20; g.lineCap = "round"; g.lineJoin = "round";
  let down = false;
  const wipe = () => { g.fillStyle = "#000"; g.fillRect(0, 0, 280, 280); };
  wipe();
  const pos = e => { const r = c.getBoundingClientRect(); return [e.clientX - r.left, e.clientY - r.top]; };
  c.onpointerdown = e => { down = true; c.setPointerCapture(e.pointerId); g.beginPath();
    const [x, y] = pos(e); g.moveTo(x, y); g.lineTo(x + 0.1, y); g.stroke(); };
  c.onpointermove = e => { if (down) { g.lineTo(...pos(e)); g.stroke(); } };
  c.onpointerup = c.onpointercancel = () => { down = false; };
  parentElement.querySelector("#clear").onclick = () => { wipe(); setTriggerValue("image", ""); };
  parentElement.querySelector("#predict").onclick = () => setTriggerValue("image", c.toDataURL("image/png"));
}""",
)


def show_prediction(x):
    probabilities = load_model().predict(x, verbose=0)[0]
    digit = int(probabilities.argmax())
    left, right = st.columns([1, 2])
    left.metric("Predicted digit", digit)
    left.metric("Confidence", f"{probabilities[digit]:.1%}")
    left.image(x[0, :, :, 0], caption="Model input (28×28)", width=140, clamp=True)
    right.bar_chart(pd.DataFrame({"probability": probabilities}), x_label="digit", y_label="probability")
    if probabilities[digit] < 0.7:
        st.warning("Low confidence. Try writing the digit larger and clearer.")


def predict_picture(picture):
    x = preprocess(picture)
    if x is None:
        st.info("No digit found in the image.")
    else:
        show_prediction(x)


st.title("✍️ Handwritten Digit Recognition")
st.caption("Deep Learning project: Convolutional Neural Network trained on MNIST")
draw_tab, upload_tab, test_tab, performance_tab = st.tabs(["Draw", "Upload", "Test samples", "Model performance"])

with draw_tab:
    st.write("Draw one digit (0–9), then press **Predict**.")
    result = draw_pad(key="pad", on_image_change=lambda: None)
    if result.image is not None:
        st.session_state.drawing = result.image
    if st.session_state.get("drawing"):
        encoded = st.session_state.drawing.split(",", 1)[1]
        predict_picture(Image.open(io.BytesIO(base64.b64decode(encoded))))

with upload_tab:
    file = st.file_uploader("Upload a photo or scan of a single digit", type=["png", "jpg", "jpeg"])
    if file:
        st.image(file, width=180)
        predict_picture(Image.open(file))

with test_tab:
    x_test, y_test = load_test_set()
    index = st.number_input("Test image number", 0, len(x_test) - 1, 0)
    st.write(f"Actual label: **{y_test[index]}**")
    show_prediction(x_test[index:index + 1])

with performance_tab:
    with open("metrics.json") as f:
        metrics = json.load(f)
    a, b, c = st.columns(3)
    a.metric("Test accuracy", f"{metrics['test_accuracy']:.2%}")
    b.metric("Test images", metrics["test"])
    c.metric("Parameters", f"{metrics['params']:,}")
    st.image("training_curves.png")
    st.image("confusion_matrix.png")
