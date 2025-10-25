import streamlit as st
import pandas as pd
import pickle
import numpy as np

st.set_page_config(
    page_title="Prediksi Penyakit Jantung",
    layout="wide"
)

@st.cache_resource
def load_artifacts():
    with open('decision_tree_model.pkl', 'rb') as f:
        model = pickle.load(f)
    with open('scaler.pkl', 'rb') as f:
        scaler = pickle.load(f)
    with open('model_columns.pkl', 'rb') as f:
        model_columns = pickle.load(f)
    return model, scaler, model_columns

model, scaler, model_columns = load_artifacts()

st.title("Aplikasi Prediksi Penyakit Jantung")
st.write(
    "<div style='text-align: center;'>Aplikasi ini menggunakan model <b>Decision Tree</b> untuk memprediksi risiko penyakit jantung berdasarkan data medis. Masukkan data pasien di bawah ini untuk memulai.</div>",
    unsafe_allow_html=True
)
st.write("---")

st.header("Input Data Pasien")

col1, col2, col3 = st.columns(3)

with col1:
    st.subheader("Data Diri & Vital")
    age = st.slider('Usia (Tahun)', 28, 77, 54)
    sex = st.selectbox('Jenis Kelamin', ('Male', 'Female'))
    trestbps = st.slider('Tekanan Darah Istirahat (mmHg)', 80, 200, 130)
    chol = st.slider('Kolesterol Serum (mg/dl)', 85, 603, 240)
    thalach = st.slider('Detak Jantung Maksimum', 60, 202, 150)

with col2:
    st.subheader("Gejala & Kondisi")
    cp = st.selectbox('Tipe Nyeri Dada (Chest Pain)', ('typical angina', 'atypical angina', 'non-anginal', 'asymptomatic'))
    fbs_display = st.selectbox('Gula Darah Puasa > 120 mg/dl', ('FALSE', 'TRUE'))
    exang_display = st.selectbox('Angina Akibat Olahraga', ('FALSE', 'TRUE'))
    oldpeak = st.slider('ST Depression akibat olahraga', 0.0, 6.2, 1.0)
    ca = st.slider('Jumlah Pembuluh Darah Utama (ca)', 0, 3, 0)

with col3:
    st.subheader("Hasil Tes Medis")
    restecg = st.selectbox('Hasil EKG Istirahat', ('normal', 'st-t abnormality', 'lv hypertrophy'))
    slope = st.selectbox('Kemiringan Puncak Latihan ST', ('upsloping', 'flat', 'downsloping'))
    thal = st.selectbox('Thalassemia (thal)', ('normal', 'fixed defect', 'reversable defect'))

# --- Mengumpulkan data input menjadi DataFrame ---
fbs = 1 if fbs_display == 'TRUE' else 0
exang = 1 if exang_display == 'TRUE' else 0

data = {
    'age': age,
    'trestbps': trestbps,
    'chol': chol,
    'thalach': thalach,
    'oldpeak': oldpeak,
    'ca': ca,
    'sex': sex,
    'cp': cp,
    'fbs': fbs,
    'restecg': restecg,
    'exang': exang,
    'slope': slope,
    'thal': thal
}
input_df = pd.DataFrame(data, index=[0])

st.write("---")
predict_button = st.button('Lakukan Prediksi')
st.write("---")

if predict_button:
    
    input_df_encoded = pd.get_dummies(input_df, columns=['sex', 'cp', 'restecg', 'slope', 'thal'])

    final_df = pd.DataFrame(columns=model_columns)
    final_df = pd.concat([final_df, input_df_encoded])
    final_df = final_df.fillna(0)
    final_df = final_df[model_columns]

    input_scaled = scaler.transform(final_df)
    
    prediction = model.predict(input_scaled)
    prediction_proba = model.predict_proba(input_scaled)
    
    with st.spinner('Menganalisis data...'):
        
        st.subheader('🔬 Hasil Analisis Model')
        res_col1, res_col2 = st.columns(2)
        
        with res_col1:
            if prediction[0] == 1:
                st.error('**BERISIKO TINGGI**', icon="💔")
                st.write("Berdasarkan data yang diberikan, model memprediksi bahwa pasien ini memiliki risiko tinggi untuk penyakit jantung.")
            else:
                st.success('**BERISIKO RENDAH**', icon="❤️")
                st.write("Berdasarkan data yang diberikan, model memprediksi bahwa pasien ini memiliki risiko rendah untuk penyakit jantung.")
        
        with res_col2:
            st.metric(label="Probabilitas Risiko Tinggi", value=f"{prediction_proba[0][1]*100:.2f}%")
            st.metric(label="Probabilitas Risiko Rendah", value=f"{prediction_proba[0][0]*100:.2f}%")
            st.progress(prediction_proba[0][1])