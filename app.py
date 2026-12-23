import json
import joblib
import pandas as pd
import streamlit as st

st.set_page_config(page_title="Prediksi Luas Kebakaran Hutan", page_icon="🔥")

MODEL_PATH = "model_forestfires.pkl"
BULAN = {"jan": "Januari", "feb": "Februari", "mar": "Maret", "apr": "April",
         "may": "Mei", "jun": "Juni", "jul": "Juli", "aug": "Agustus",
         "sep": "September", "oct": "Oktober", "nov": "November", "dec": "Desember"}
# kolom: (label, batas bawah, batas atas, nilai awal)
INPUT = {
    "FFMC": ("Indeks FFMC", 0.0, 101.0, 91.6),
    "DMC": ("Indeks DMC", 0.0, 400.0, 108.3),
    "DC": ("Indeks DC", 0.0, 1000.0, 664.2),
    "ISI": ("Indeks ISI", 0.0, 60.0, 8.4),
    "temp": ("Suhu (°C)", 0.0, 50.0, 19.3),
    "RH": ("Kelembapan relatif (%)", 0.0, 100.0, 42.0),
    "wind": ("Kecepatan angin (km/jam)", 0.0, 20.0, 4.0),
    "rain": ("Curah hujan (mm/m²)", 0.0, 10.0, 0.0),
}


@st.cache_resource
def muat_model(path):
    return joblib.load(path)


try:
    model = muat_model(MODEL_PATH)
    with open("info_model.json") as f:
        info = json.load(f)
except FileNotFoundError as e:
    st.error(f"File '{e.filename}' tidak ditemukan. Letakkan satu folder dengan aplikasi.")
    st.stop()
except Exception as e:
    st.error(f"Model gagal dimuat: {e}")
    st.stop()

st.title("🔥 Prediksi Luas Kebakaran Hutan")
st.write("Isi kondisi cuaca dan indeks kebakaran untuk memperkirakan luas area terbakar.")

nilai = {"month": st.selectbox("Bulan", list(BULAN), index=7, format_func=BULAN.get)}
kolom = st.columns(2)
for i, (nama, (label, bawah, atas, awal)) in enumerate(INPUT.items()):
    nilai[nama] = kolom[i % 2].number_input(label, bawah, atas, awal, step=0.1)

if st.button("Prediksi luas terbakar"):
    if nilai["temp"] == 0 and nilai["RH"] == 0 and nilai["wind"] == 0:
        st.error("Suhu, kelembapan, dan angin semuanya 0. Isi dengan data cuaca yang sebenarnya.")
    else:
        luar = [INPUT[f][0] for f, (bawah, atas) in info["rentang"].items()
                if not bawah <= nilai[f] <= atas]
        if nilai["month"] not in info["bulan"]:
            luar.append("Bulan")
        if luar:
            st.warning("Di luar data latih: " + ", ".join(luar) + ". Prediksi kurang andal.")
        try:
            hasil = max(float(model.predict(pd.DataFrame([nilai]))[0]), 0.0)
        except Exception as e:
            st.error(f"Prediksi gagal dilakukan: {e}")
        else:
            st.metric("Perkiraan luas terbakar", f"{hasil:.2f} ha")

st.subheader("Tentang model")
st.write("Regresi linear berganda pada log(1 + area), dengan StandardScaler dan OneHotEncoder. "
         "Dataset: Forest Fires (517 baris), 80% data latih dan 20% data uji.")
k1, k2, k3 = st.columns(3)
k1.metric("MAE (ha)", f"{info['mae']:.2f}")
k2.metric("RMSE (ha)", f"{info['rmse']:.2f}")
k3.metric("R²", f"{info['r2']:.3f}")
st.caption("R² mendekati nol atau negatif berarti model belum mampu menjelaskan variasi luas "
           "kebakaran. Gunakan hasil hanya untuk latihan.")
st.subheader("Rata-rata luas terbakar per bulan")
try:
    data = pd.read_csv("forestfires.csv")
except FileNotFoundError:
    st.error("File 'forestfires.csv' tidak ditemukan, grafik tidak dapat ditampilkan.")
else:
    rata = data.groupby("month")["area"].mean().reindex(list(BULAN), fill_value=0)
    rata.index = [f"{i:02d} {BULAN[b]}" for i, b in enumerate(rata.index, start=1)]
    st.bar_chart(rata.rename("Rata-rata area (ha)"))
    st.caption("Sumber: forestfires.csv. Beberapa bulan hanya punya sedikit data, "
               "jadi rata-ratanya kurang mewakili.")