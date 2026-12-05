"""Model testi sayfası (iskelet; içerik 10.–11. adımlarda)."""
import streamlit as st

import common

st.title("Model testi")
common.step_placeholder(
    "10.–11. adımlarda",
    "örnek CSV ya da yüklenen CSV ile seçili modelden pencere bazında tahmin ve olasılıklar; "
    "etiket varsa makro F1, ikili F1, sınıf bazında F1 ve karışıklık matrisi.",
)
