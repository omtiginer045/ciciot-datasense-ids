"""Arayüzün giriş noktası: `streamlit run app/main.py` (repo kökünden ya da herhangi bir klasörden).

Çok sayfalı yapı `st.navigation` + `st.Page` ile kurulur: sayfa adları ve sırası burada
tek yerde Türkçe yazılır (dosya adlarından türetilmez), kenar çubuğu her sayfada bir kez
burada çizilir. Sayfaların kodu `app/views/` altındadır.
"""
import sys
from pathlib import Path

import streamlit as st

APP_DIR = Path(__file__).resolve().parent
if str(APP_DIR) not in sys.path:          # `streamlit run` ekler; AppTest gibi başka çalıştırıcılar için
    sys.path.insert(0, str(APP_DIR))

import common  # noqa: E402

st.set_page_config(page_title="IoT Saldırı Tespiti", page_icon=":material/shield:", layout="wide")

PAGES = [
    st.Page(APP_DIR / "views" / "home.py", title="Ana sayfa", icon=":material/home:", default=True),
    st.Page(APP_DIR / "views" / "dataset.py", title="Veri seti", icon=":material/table_chart:"),
    st.Page(APP_DIR / "views" / "model_test.py", title="Model testi", icon=":material/science:"),
    st.Page(APP_DIR / "views" / "cross.py", title="Çapraz karşılaştırma", icon=":material/compare_arrows:"),
    st.Page(APP_DIR / "views" / "about.py", title="Hakkında", icon=":material/info:"),
]

page = st.navigation(PAGES)

try:
    results = common.get_results()
except common.AppDataError as exc:
    results = None
    common.show_error(exc)

common.render_sidebar(results)
page.run()
