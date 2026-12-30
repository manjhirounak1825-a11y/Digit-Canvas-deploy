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
    @import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700&family=Manrope:wght@700;800&display=swap');

    :root {
        --ink: #172033;
        --muted: #68748a;
        --brand: #635bff;
        --brand-dark: #4c46d9;
        --line: #e8eaf2;
    }

    html, body, [class*="css"] {
        font-family: "DM Sans", sans-serif;
    }

    .stApp {
        background:
            radial-gradient(circle at 12% 8%, rgba(99, 91, 255, 0.10), transparent 22rem),
            radial-gradient(circle at 92% 16%, rgba(45, 212, 191, 0.09), transparent 20rem),
            #f7f8fc;
    }
    .stApp > header {
        background: transparent;
    }
    [data-testid="stHeader"] {
        background: transparent;
    }
    #MainMenu, footer {
        visibility: hidden;
    }
    .block-container {
        max-width: 1180px;
        padding-top: 2rem;
        padding-bottom: 3rem;
    }

    .brand-row {
        display: flex;
        align-items: center;
        justify-content: space-between;
        margin: 0 0 1.1rem;
    }
    .brand {
        display: flex;
        align-items: center;
        gap: 0.65rem;
        color: var(--ink);
        font-family: "Manrope", sans-serif;
        font-size: 1.05rem;
        font-weight: 800;
        letter-spacing: -0.02em;
    }
    .brand-mark {
        display: grid;
        place-items: center;
        width: 38px;
        height: 38px;
        border-radius: 12px;
        background: linear-gradient(135deg, #746cff 0%, #5047d7 100%);
        color: white;
        font-size: 1.1rem;
        box-shadow: 0 8px 18px rgba(99, 91, 255, 0.22);
    }
    .status-chip {
        display: inline-flex;
        align-items: center;
        gap: 0.45rem;
        padding: 0.48rem 0.72rem;
        border: 1px solid #e4e7ef;
        border-radius: 999px;
        background: rgba(255, 255, 255, 0.86);
        color: #64748b;
        font-size: 0.78rem;
        font-weight: 700;
    }
    .status-dot {
        width: 7px;
        height: 7px;
        border-radius: 50%;
        background: #34d399;
        box-shadow: 0 0 0 3px rgba(52, 211, 153, 0.13);
    }

    .hero {
        position: relative;
        overflow: hidden;
        padding: 1.55rem 1.75rem;
        border-radius: 20px;
        background: linear-gradient(115deg, #1f2942 0%, #293653 58%, #3b4566 100%);
        box-shadow: 0 18px 38px rgba(31, 41, 66, 0.14);
        margin-bottom: 1.35rem;
    }
    .hero::after {
        content: "";
        position: absolute;
        right: -3.5rem;
        top: -5.5rem;
        width: 14rem;
        height: 14rem;
        border: 1.5rem solid rgba(255, 255, 255, 0.055);
        border-radius: 50%;
    }
    .hero h1 {
        position: relative;
        z-index: 1;
        color: #ffffff;
        font-family: "Manrope", sans-serif;
        font-size: clamp(1.55rem, 2.5vw, 2.15rem);
        line-height: 1.15;
        letter-spacing: -0.035em;
        margin: 0 0 0.45rem;
    }
    .hero p {
        position: relative;
        z-index: 1;
        color: #cbd4e6;
        font-size: 0.98rem;
        margin: 0;
    }

    [data-testid="stVerticalBlockBorderWrapper"] {
        border-radius: 18px !important;
        border: 1px solid var(--line) !important;
        background: rgba(255, 255, 255, 0.96);
        box-shadow: 0 12px 30px rgba(35, 43, 66, 0.055);
    }
    [data-testid="stVerticalBlockBorderWrapper"] > div {
        padding: 0.25rem;
    }

    [data-testid="stButton"] button {
        width: 100%;
        border-radius: 11px;
        min-height: 3.05rem;
        font-weight: 700;
        transition: transform 160ms ease, box-shadow 160ms ease, background 160ms ease;
    }
    [data-testid="stButton"] button:hover {
        transform: translateY(-1px);
    }
    [data-testid="stButton"] button[kind="primary"] {
        border: 0;
        background: linear-gradient(135deg, var(--brand), var(--brand-dark));
        color: white;
        box-shadow: 0 9px 20px rgba(99, 91, 255, 0.22);
    }
    [data-testid="stButton"] button[kind="secondary"] {
        background: #f8f9fc;
        color: #566176;
        border: 1px solid #e5e7ef;
        box-shadow: none;
    }

    .section-title {
        color: var(--ink);
        font-family: "Manrope", sans-serif;
        font-size: 1.12rem;
        font-weight: 800;
        letter-spacing: -0.025em;
        margin-bottom: 0.2rem;
    }
    .section-subtitle {
        color: var(--muted);
        font-size: 0.9rem;
        margin-bottom: 0.9rem;
    }
    [data-testid="stImage"] img {
        border-radius: 10px;
        background: #111827;
    }
    iframe[title="streamlit_drawable_canvas.st_canvas"] {
        width: 320px !important;
        height: 320px !important;
        max-width: 100% !important;
    }
    [data-testid="stMetric"] {
        background: #f8f9fc;
        border: 1px solid #eceef4;
        border-radius: 13px;
        padding: 0.7rem 0.8rem;
    }
    [data-testid="stMetricLabel"],
    [data-testid="stMetricLabel"] p {
        color: #738096 !important;
        font-weight: 700;
    }
    [data-testid="stMetricValue"] {
        color: var(--ink) !important;
        font-family: "Manrope", sans-serif;
        font-size: 1.85rem !important;
        font-weight: 800;
    }
    [data-testid="stCaptionContainer"],
    [data-testid="stCaptionContainer"] p {
        color: #7a8599 !important;
    }
    .idle-state {
        min-height: 124px;
        display: grid;
        place-items: center;
        text-align: center;
        border: 1px dashed #dfe3ec;
        border-radius: 14px;
        background: #fafbfe;
        color: #8791a5;
        font-size: 0.86rem;
        padding: 1rem;
    }
    .idle-icon {
        display: grid;
        place-items: center;
        width: 42px;
        height: 42px;
        margin: 0 auto 0.55rem;
        border-radius: 50%;
        background: #efefff;
        color: #635bff;
        font-size: 1.1rem;
    }
    .prediction-label {
        color: #8791a5;
        font-size: 0.78rem;
        font-weight: 700;
        text-transform: uppercase;
        letter-spacing: 0.08em;
        margin: 0.85rem 0 0.45rem;
    }
    .confidence-row {
        display: grid;
        grid-template-columns: 1.5rem 1fr 3.2rem;
        align-items: center;
        gap: 0.55rem;
        margin: 0.42rem 0;
        color: #59647a;
        font-size: 0.82rem;
    }
    .confidence-track {
        height: 7px;
        overflow: hidden;
        border-radius: 999px;
        background: #edf0f5;
    }
    .confidence-fill {
        height: 100%;
        border-radius: 999px;
        background: linear-gradient(90deg, #746cff, #5b54d9);
    }

    @media (max-width: 720px) {
        .block-container {
            padding: 1rem 0.75rem 2rem;
        }
        .hero {
            padding: 1.25rem;
        }
        .brand-row {
            padding: 0 0.15rem;
        }
        .status-chip {
            display: none;
        }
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
    <div class="brand-row">
        <div class="brand">
            <span class="brand-mark">✦</span>
            <span>Digit Canvas</span>
        </div>
        <div class="status-chip"><span class="status-dot"></span> Model ready</div>
    </div>
    <div class="hero">
        <h1>Handwritten Digit Recognition</h1>
        <p>Draw a digit from 0 to 9 and let AI recognize it instantly.</p>
    </div>
    """,
    unsafe_allow_html=True,
)

left_column, right_column = st.columns([1.12, 0.88], gap="large")

with left_column:
    with st.container(border=True):
        st.markdown(
            '<div class="section-title">Draw your digit</div>'
            '<div class="section-subtitle">Use a mouse or touchscreen for the best result</div>',
            unsafe_allow_html=True,
        )
        canvas_column, canvas_spacer = st.columns([1, 0.16], gap="small")
        with canvas_column:
            canvas_result = st_canvas(
                fill_color="rgba(255, 255, 255, 0.3)",
                stroke_width=20,
                stroke_color="white",
                background_color="#20293b",
                height=320,
                width=320,
                drawing_mode="freedraw",
                display_toolbar=False,
                key=f"digit_canvas_{st.session_state.digit_canvas_version}",
            )
        st.button(
            "Clear drawing",
            type="secondary",
            on_click=clear_digit_canvas,
            use_container_width=True,
        )

model_input = None
if canvas_result.image_data is not None:
    model_input = prepare_canvas_image(canvas_result.image_data)

with right_column:
    with st.container(border=True):
        st.markdown(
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
                    width=118,
                )
            else:
                st.markdown(
                    '<div class="idle-state"><div><div class="idle-icon">✎</div>Waiting for a drawing</div></div>',
                    unsafe_allow_html=True,
                )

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
                st.markdown(
                    '<div class="prediction-label">Top predictions</div>',
                    unsafe_allow_html=True,
                )

                top_indices = np.argsort(probabilities)[-3:][::-1]
                for index in top_indices:
                    probability = float(probabilities[index])
                    st.markdown(
                        '<div class="confidence-row">'
                        f'<strong>{index}</strong>'
                        '<div class="confidence-track">'
                        f'<div class="confidence-fill" style="width:{probability:.1%}"></div>'
                        '</div>'
                        f'<span>{probability:.1%}</span>'
                        '</div>',
                        unsafe_allow_html=True,
                    )
                st.caption("Powered by a CNN trained on the MNIST dataset.")
        else:
            st.caption("Draw a digit, then select Predict digit.")
