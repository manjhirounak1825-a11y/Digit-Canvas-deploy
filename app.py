import numpy as np
import streamlit as st
from PIL import Image
from streamlit_drawable_canvas import st_canvas
import tensorflow as tf
from tensorflow import keras


st.set_page_config(
    page_title="Digit Recognizer",
    page_icon="✏️",
    layout="wide",
)


st.markdown(
    """
    <style>
    .stApp {
        background: linear-gradient(135deg, #eef2ff 0%, #faf5ff 55%, #fff7ed 100%);
    }
    [data-testid="stHeader"] {
        background: transparent;
    }
    .hero {
        padding: 1.25rem 1.5rem 1rem;
        border-radius: 22px;
        background: rgba(255, 255, 255, 0.82);
        border: 1px solid rgba(99, 102, 241, 0.12);
        box-shadow: 0 12px 35px rgba(79, 70, 229, 0.10);
        margin-bottom: 1.25rem;
    }
    .hero h1 {
        color: #1e1b4b;
        margin-bottom: 0.35rem;
    }
    .hero p {
        color: #64748b;
        font-size: 1.05rem;
        margin: 0;
    }
    [data-testid="stButton"] button {
        width: 100%;
        border-radius: 12px;
        border: 0;
        min-height: 3.25rem;
        font-weight: 700;
        background: linear-gradient(135deg, #4f46e5, #7c3aed);
        color: white;
        box-shadow: 0 8px 20px rgba(79, 70, 229, 0.25);
    }
    [data-testid="stButton"] button:hover {
        background: linear-gradient(135deg, #4338ca, #6d28d9);
        color: white;
        border: 0;
    }
    .canvas-card, .result-card {
        background: rgba(255, 255, 255, 0.88);
        border: 1px solid rgba(148, 163, 184, 0.18);
        border-radius: 20px;
        padding: 1.25rem;
        box-shadow: 0 12px 32px rgba(15, 23, 42, 0.08);
        height: 100%;
    }
    .section-title {
        color: #312e81;
        font-weight: 750;
        margin-bottom: 0.15rem;
    }
    .section-subtitle {
        color: #94a3b8;
        font-size: 0.9rem;
        margin-bottom: 1rem;
    }
    [data-testid="stImage"] img {
        border-radius: 12px;
    }
    [data-testid="stMetric"] {
        background: #f8fafc;
        border: 1px solid #e2e8f0;
        border-radius: 14px;
        padding: 0.75rem 1rem;
    }
    [data-testid="stMetricLabel"],
    [data-testid="stMetricLabel"] p {
        color: #475569 !important;
        font-weight: 700;
    }
    [data-testid="stMetricValue"] {
        color: #1e1b4b !important;
        font-size: 2rem !important;
        font-weight: 800;
    }
    [data-testid="stMetricDelta"] {
        color: #475569 !important;
    }
    .prediction-result-title {
        color: #1e1b4b !important;
        font-size: 1.35rem;
        font-weight: 800;
        margin: 0.75rem 0;
    }
    [data-testid="stCaptionContainer"],
    [data-testid="stCaptionContainer"] p {
        color: #475569 !important;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


@st.cache_resource
def load_canvas_classifier():
    model_path = "mnist_digit_cnn.keras"
    if __import__("os").path.exists(model_path):
        return keras.models.load_model(model_path)

    with np.load("C:/Users/ROUNAK/.keras/datasets/mnist.npz") as mnist:
        train_images = mnist["x_train"].astype(np.float32) / 255.0
        train_labels = mnist["y_train"]

    model = keras.Sequential([
        keras.layers.Input(shape=(28, 28, 1)),
        keras.layers.Conv2D(32, (3, 3), activation="relu"),
        keras.layers.MaxPooling2D((2, 2)),
        keras.layers.Conv2D(64, (3, 3), activation="relu"),
        keras.layers.MaxPooling2D((2, 2)),
        keras.layers.Flatten(),
        keras.layers.Dense(128, activation="relu"),
        keras.layers.Dropout(0.25),
        keras.layers.Dense(10, activation="softmax"),
    ])
    model.compile(
        optimizer="adam",
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )
    model.fit(
        train_images[..., np.newaxis],
        train_labels,
        epochs=7,
        batch_size=128,
        validation_split=0.1,
        verbose=0,
    )
    model.save(model_path)
    return model


def prepare_canvas_image(image_data: np.ndarray) -> np.ndarray | None:
    grayscale = Image.fromarray(image_data.astype("uint8")).convert("L")
    pixels = np.asarray(grayscale)
    ys, xs = np.where(pixels > 60)
    if len(xs) == 0:
        return None

    left, right = xs.min(), xs.max() + 1
    top, bottom = ys.min(), ys.max() + 1
    digit = grayscale.crop((left, top, right, bottom))
    target_size = 20
    digit.thumbnail((target_size, target_size), Image.Resampling.LANCZOS)
    resized_width, resized_height = digit.size
    canvas = Image.new("L", (28, 28), 0)
    canvas.paste(
        digit,
        ((28 - resized_width) // 2, (28 - resized_height) // 2),
    )
    normalized = np.asarray(canvas, dtype=np.float32) / 255.0
    total_ink = normalized.sum()
    if total_ink > 0:
        rows, columns = np.indices(normalized.shape)
        center_x = float((normalized * columns).sum() / total_ink)
        center_y = float((normalized * rows).sum() / total_ink)
        offset_x = int(round(13.5 - center_x))
        offset_y = int(round(13.5 - center_y))
        centered_canvas = Image.new("L", (28, 28), 0)
        centered_canvas.paste(canvas, (offset_x, offset_y))
        normalized = np.asarray(centered_canvas, dtype=np.float32) / 255.0
    return normalized.reshape(1, 28, 28, 1)


if "digit_canvas_version" not in st.session_state:
    st.session_state.digit_canvas_version = 0


def clear_digit_canvas():
    st.session_state.digit_canvas_version += 1


st.markdown(
    """
    <div class="hero">
        <h1>Handwritten Digit Recognition</h1>
        <p>Draw a digit from 0 to 9 and let AI recognize it instantly.</p>
    </div>
    """,
    unsafe_allow_html=True,
)

left_column, right_column = st.columns([1.15, 0.85], gap="large")

with left_column:
    st.markdown(
        '<div class="canvas-card">'
        '<div class="section-title">Draw your digit</div>'
        '<div class="section-subtitle">Use a mouse or touchscreen for the best result</div>',
        unsafe_allow_html=True,
    )
    canvas_result = st_canvas(
        fill_color="rgba(255, 255, 255, 0.3)",
        stroke_width=18,
        stroke_color="white",
        background_color="#111827",
        height=300,
        width=300,
        drawing_mode="freedraw",
        return_image_data=True,
        key=f"digit_canvas_{st.session_state.digit_canvas_version}",
    )
    st.button(
        "Clear drawing",
        type="secondary",
        on_click=clear_digit_canvas,
        use_container_width=True,
    )
    st.markdown("</div>", unsafe_allow_html=True)

model_input = None
if canvas_result.image_data is not None:
    model_input = prepare_canvas_image(canvas_result.image_data)

with right_column:
    st.markdown(
        '<div class="result-card">'
        '<div class="section-title">Prediction</div>'
        '<div class="section-subtitle">Model-ready preview and confidence</div>',
        unsafe_allow_html=True,
    )

    preview_column, button_column = st.columns([0.72, 1.28], gap="medium")
    with preview_column:
        if model_input is not None:
            st.image(
                model_input[0, :, :, 0],
                caption="28 x 28 preview",
                clamp=True,
                width=130,
            )
        else:
            st.info("Waiting for a drawing")

    with button_column:
        st.write("")
        predict_clicked = st.button("Predict digit", type="primary")

    if predict_clicked:
        if model_input is None:
            st.warning("Draw a digit on the canvas first.")
        else:
            model = load_canvas_classifier()
            probabilities = model.predict(model_input, verbose=0)[0]
            prediction = int(np.argmax(probabilities))
            confidence = probabilities[prediction]

            st.markdown(
                '<h3 class="prediction-result-title">Result</h3>',
                unsafe_allow_html=True,
            )
            metric_column, confidence_column = st.columns(2)
            metric_column.metric("Digit", prediction)
            confidence_column.metric("Confidence", f"{confidence:.1%}")
            st.progress(float(confidence))
            st.caption("Powered by a CNN trained on the MNIST handwritten-digit dataset.")
    else:
        st.caption("Draw a digit, then select Predict digit.")

    st.markdown("</div>", unsafe_allow_html=True)
