import numpy as np
import streamlit as st
from PIL import Image

try:
    from ai_edge_litert.interpreter import Interpreter
except ImportError:
    try:
        from tflite_runtime.interpreter import Interpreter
    except ImportError:
        import tensorflow as tf
        Interpreter = tf.lite.Interpreter

st.set_page_config(
    page_title="Klasifikasi Penyakit Daun Singkong",
    page_icon="🌿",
    layout="centered",
)

st.title("Klasifikasi Penyakit Daun Singkong")
st.write("Unggah foto daun singkong untuk memprediksi kondisi daun menggunakan model TFLite.")

# Sesuaikan urutan label ini dengan class_indices saat training di Colab
LABELS = [
    "Cassava Bacterial Blight (CBB)",
    "Cassava Brown Streak Disease (CBSD)",
    "Cassava Green Mottle (CGM)",
    "Cassava Mosaic Disease (CMD)",
    "Healthy",
]

MODEL_PATH = "cassava_model.tflite"


@st.cache_resource
def load_model(model_path: str):
    interpreter = Interpreter(model_path=model_path)
    interpreter.allocate_tensors()
    return interpreter


try:
    interpreter = load_model(MODEL_PATH)
except Exception as e:
    st.error(f"Gagal memuat model '{MODEL_PATH}'. Pastikan file berada di folder yang sama dengan app.py.\n\nDetail: {e}")
    st.stop()

input_details = interpreter.get_input_details()
output_details = interpreter.get_output_details()
height, width = int(input_details[0]["shape"][1]), int(input_details[0]["shape"][2])
input_dtype = input_details[0]["dtype"]

with st.sidebar:
    st.header("Pengaturan Preprocessing")
    norm_mode = st.radio(
        "Normalisasi piksel (samakan dengan saat training):",
        options=["0 sampai 1 (img / 255.0)", "-1 sampai 1 (MobileNet preprocess_input)"],
        index=0,
    )

uploaded_file = st.file_uploader("Pilih gambar daun singkong", type=["jpg", "jpeg", "png"])

if uploaded_file is not None:
    image = Image.open(uploaded_file).convert("RGB")
    st.image(image, caption="Gambar yang diunggah", use_container_width=True)

    img_resized = image.resize((width, height))
    img_array = np.array(img_resized)

    if input_dtype == np.uint8:
        input_data = np.expand_dims(img_array.astype(np.uint8), axis=0)
    else:
        img_float = img_array.astype(np.float32)
        if norm_mode.startswith("0 sampai 1"):
            img_float = img_float / 255.0
        else:
            img_float = (img_float / 127.5) - 1.0
        input_data = np.expand_dims(img_float, axis=0)

    interpreter.set_tensor(input_details[0]["index"], input_data)
    interpreter.invoke()
    predictions = interpreter.get_tensor(output_details[0]["index"])[0]

    # Jika output berupa uint8 terkuantisasi, ubah ke skala probabilitas
    if output_details[0]["dtype"] == np.uint8:
        scale, zero_point = output_details[0]["quantization"]
        predictions = (predictions.astype(np.float32) - zero_point) * scale

    pred_idx = int(np.argmax(predictions))
    confidence = float(predictions[pred_idx]) * 100

    st.subheader(f"Prediksi: {LABELS[pred_idx]}")
    st.write(f"Tingkat keyakinan: **{confidence:.2f}%**")

    st.write("Detail probabilitas per kelas:")
    prob_dict = {
        LABELS[i]: float(predictions[i])
        for i in range(min(len(LABELS), len(predictions)))
    }
    st.bar_chart(prob_dict)