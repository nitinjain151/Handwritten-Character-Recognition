import streamlit as st
import numpy as np
from PIL import Image
from tensorflow.keras.models import load_model

model = load_model("models/handwritten_character_model.keras")

st.title("Handwritten Digit Recognition")

uploaded_file = st.file_uploader("Upload a digit image", type=["png","jpg","jpeg"])

if uploaded_file:

    image = Image.open(uploaded_file).convert("L")
    image = image.resize((28,28))

    img = np.array(image)

    img = 255 - img

    img = img.astype("float32") / 255.0

    img = img.reshape(1,28,28,1)

    prediction = model.predict(img)

    digit = np.argmax(prediction)

    st.image(image,width=150)

    st.success(f"Predicted Digit: {digit}")