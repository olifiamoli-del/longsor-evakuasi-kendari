import joblib
import pandas as pd
import streamlit as st
import folium
from streamlit_folium import st_folium
from ucs_helper import NODES_KENDARI, TITIK_EVAKUASI, uniform_cost_search

st.set_page_config(
    page_title="Peringatan Dini Longsor & Rute Evakuasi Kendari",
    page_icon="⛰️",
    layout="wide"
)

st.title("⛰️ Sistem Peringatan Dini Tanah Longsor & Rute Evakuasi Kota Kendari")
st.markdown(
    "Integrasi Klasifikasi **AdaBoost vs Decision Tree** (Data Kemiringan Lereng & Curah Hujan BMKG Kendari) "
    "serta Pencarian Jalur Evakuasi Aman Menggunakan **Uniform Cost Search (UCS)**."
)

# Load model dan metrik
@st.cache_resource
def load_artifacts():
    dt = joblib.load("models/decision_tree_longsor.joblib")
    ab = joblib.load("models/adaboost_longsor.joblib")
    metrics = pd.read_csv("models/perbandingan_model.csv")
    rain = pd.read_csv("data_clean/curah_hujan_bmkg_kendari.csv")
    return dt, ab, metrics, rain

dt_model, ab_model, df_metrics, df_rain = load_artifacts()

tab1, tab2, tab3 = st.tabs([
    "🚨 Simulasi Peringatan Dini & Rute UCS",
    "📊 Perbandingan AdaBoost vs Decision Tree",
    "🌧️ Eksplorasi Data BMKG & Lereng Kendari"
])

with tab1:
    col_input, col_map = st.columns([1, 1.4])

    with col_input:
        st.subheader("Parameter Lokasi & Cuaca")
        lokasi_asal = st.selectbox(
            "Pilih Wilayah Pemantauan / Titik Awal Evakuasi:",
            [n for n in NODES_KENDARI.keys() if n not in TITIK_EVAKUASI]
        )

        slope_label = st.selectbox(
            "Kelas Kemiringan Lereng (Data DEM/GIS Kendari):",
            [
                "0-8% (Datar)",
                "8-15% (Landai)",
                "15-25% (Agak Curam)",
                "25-45% (Curam)",
                ">45% (Sangat Curam)"
            ],
            index=3
        )
        slope_dict = {
            "0-8% (Datar)": (1, 4.0),
            "8-15% (Landai)": (2, 11.5),
            "15-25% (Agak Curam)": (3, 20.0),
            "25-45% (Curam)": (4, 35.0),
            ">45% (Sangat Curam)": (5, 52.0),
        }
        slope_rank, slope_pct = slope_dict[slope_label]

        curah_hujan = st.slider(
            "Curah Hujan Bulanan / Akumulasi (mm) [BMKG WMO 97144]:",
            min_value=0.0, max_value=450.0, value=273.5, step=0.5
        )

        lc_label = st.selectbox(
            "Tutupan Lahan:",
            ["Hutan Rapat", "Kebun Campuran", "Semak Belukar", "Permukiman", "Lahan Terbuka"],
            index=3
        )
        lc_dict = {
            "Hutan Rapat": 1,
            "Kebun Campuran": 2,
            "Semak Belukar": 3,
            "Permukiman": 4,
            "Lahan Terbuka": 5
        }
        lc_code = lc_dict[lc_label]

        model_pilihan = st.radio("Algoritma Klasifikasi Aktif:", ["AdaBoost", "Decision Tree"], horizontal=True)

        # Prediksi status peringatan dini
        X_input = pd.DataFrame([{
            "slope_rank": slope_rank,
            "slope_pct": slope_pct,
            "curah_hujan_mm": curah_hujan,
            "tutupan_lahan_kode": lc_code
        }])

        pred_code = ab_model.predict(X_input)[0] if model_pilihan == "AdaBoost" else dt_model.predict(X_input)[0]
        label_names = {0: "Aman", 1: "Waspada", 2: "Siaga", 3: "Awas"}
        status_hasil = label_names[int(pred_code)]

        warna_box = {"Aman": "green", "Waspada": "blue", "Siaga": "orange", "Awas": "red"}[status_hasil]
        st.markdown(f"### Status Peringatan Dini: :{warna_box}[**{status_hasil.upper()}**]")

        # Hitung rute evakuasi UCS
        hasil_ucs = uniform_cost_search(lokasi_asal, TITIK_EVAKUASI, status_hasil)
        if hasil_ucs:
            st.success(f"**Titik Evakuasi Terdekat:** {hasil_ucs['tujuan']}")
            m1, m2, m3 = st.columns(3)
            m1.metric("Jarak Tempuh", f"{hasil_ucs['total_jarak_km']} km")
            m2.metric("Estimasi Waktu", f"{hasil_ucs['estimasi_waktu_menit']} mnt")
            m3.metric("Biaya Graf UCS", f"{hasil_ucs['total_biaya_ucs']}")
            st.write("**Urutan Jalur Evakuasi UCS:**")
            st.info(" ➡️ ".join(hasil_ucs["rute"]))

    with col_map:
        st.subheader("Peta Interaktif Jalur Evakuasi Kota Kendari (UCS)")
        lat_awal, lon_awal = NODES_KENDARI[lokasi_asal]
        peta = folium.Map(location=[lat_awal, lon_awal], zoom_start=13)

        # Tandai semua titik evakuasi aman
        for evak in TITIK_EVAKUASI:
            elat, elon = NODES_KENDARI[evak]
            folium.Marker(
                [elat, elon],
                popup=evak,
                tooltip=evak,
                icon=folium.Icon(color="green", icon="plus-sign")
            ).add_to(peta)

        # Tandai titik awal
        folium.Marker(
            [lat_awal, lon_awal],
            popup=f"Titik Awal: {lokasi_asal} ({status_hasil})",
            tooltip=lokasi_asal,
            icon=folium.Icon(color="red" if status_hasil in ["Siaga", "Awas"] else "orange", icon="warning-sign")
        ).add_to(peta)

        # Gambar polyline rute UCS
        if hasil_ucs:
            coords = [NODES_KENDARI[n] for n in hasil_ucs["rute"]]
            folium.PolyLine(
                coords,
                color="red" if status_hasil in ["Siaga", "Awas"] else "blue",
                weight=5,
                opacity=0.85,
                tooltip=f"Rute UCS ({hasil_ucs['total_jarak_km']} km)"
            ).add_to(peta)

        st_folium(peta, width=700, height=500)

with tab2:
    st.subheader("Evaluasi Performa Model Klasifikasi (Data Uji 20%)")
    st.dataframe(df_metrics, use_container_width=True)
    st.bar_chart(df_metrics.set_index("Model")[["Akurasi (%)", "Presisi (%)", "Recall (%)", "F1-Score (%)"]])

with tab3:
    st.subheader("Data Curah Hujan Bulanan BMKG Kendari (WMO 97144: Des 2024 – Nov 2026)")
    st.line_chart(df_rain.set_index("Periode")["rainfall_mm"])
    st.dataframe(df_rain, use_container_width=True)