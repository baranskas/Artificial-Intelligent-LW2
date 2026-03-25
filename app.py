import streamlit as st
import tensorflow as tf
from PIL import Image
import numpy as np
import os

# --- 1. KONFIGŪRACIJA ---
# Čia surašyk tikslius savo failų pavadinimus
MODELS_CONFIG = {
    "VGG16": "best_vgg16_model.keras",
    "ResNet50": "best_resnet50_model.keras",
    "MobileNetV2": "best_mobilenetv2_model.keras",
    "EfficientNetB0": "best_efficientnetb0_model.keras",
    "InceptionV3": "best_inceptionv3_model.keras"
}

CLASS_NAMES = ['daisy', 'dandelion', 'rose', 'sunflower', 'tulip']
IMG_SIZE = (256, 256)

# --- 2. FUNKCIJOS ---
@st.cache_resource
def load_selected_model(model_name):
    model_path = MODELS_CONFIG[model_name]
    if os.path.exists(f'models/{model_path}'):
        return tf.keras.models.load_model(f'models/{model_path}')
    else:
        st.error(f"Klaida: Failas {model_path} nerastas!")
        return None

# --- 3. NAUDOTOJO SĄSAJA (ŠONINIS MENIU) ---
st.sidebar.title("Nustatymai")
selected_model_name = st.sidebar.selectbox(
    "Pasirinkite modelį prognozei:",
    list(MODELS_CONFIG.keys())
)

st.title("🌸 Gėlių klasifikavimo sistema")
st.write(f"Dabartinis modelis: **{selected_model_name}**")

# Krauname pasirinktą modelį
model = load_selected_model(selected_model_name)

# --- 4. VAIZDO ĮKĖLIMAS IR PROGNOZĖ ---
uploaded_file = st.file_uploader("Įkelkite gėlės nuotrauką (JPG, PNG)...", type=["jpg", "jpeg", "png"])

if uploaded_file is not None and model is not None:
    # Rodome vaizdą
    image = Image.open(uploaded_file).convert('RGB')
    col1, col2 = st.columns(2)
    
    with col1:
        st.image(image, caption='Originalus vaizdas', use_container_width=True)
    
    # Paruošimas
    img_resized = image.resize(IMG_SIZE)
    img_array = tf.keras.preprocessing.image.img_to_array(img_resized)
    img_array = np.expand_dims(img_array, axis=0)
    
    # Svarbu: Kai kurie modeliai (pvz VGG16, ResNet) reikalauja specifinio preprocessingo.
    # Jei tavo modeliai buvo mokyti su preprocess_input sluoksniu viduje, papildomai nieko daryti nereikia.
    # Jei ne - čia reikėtų pridėti sąlygas pagal selected_model_name.

    with col2:
        st.write("🔍 **Analizės rezultatai:**")
        predictions = model.predict(img_array)
        
        # Surandame geriausią klasę
        idx = np.argmax(predictions[0])
        predicted_class = CLASS_NAMES[idx]
        confidence = predictions[0][idx] * 100

        st.metric(label="Spėjimas", value=predicted_class.capitalize())
        st.metric(label="Patikimumas", value=f"{confidence:.2f}%")

    st.divider()
    st.write("📊 **Tikimybių pasiskirstymas tarp visų klasių:**")
    
    # Sukuriame stulpelinę diagramą klasių palyginimui
    for i, class_label in enumerate(CLASS_NAMES):
        prob = predictions[0][i]
        st.write(f"{class_label.capitalize()}: {prob*100:.1f}%")
        st.progress(float(prob))

else:
    st.info("Prašome įkelti nuotrauką kairėje pusėje arba viršuje.")
