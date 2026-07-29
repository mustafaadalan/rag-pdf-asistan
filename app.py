"""
PDF Soru-Cevap Asistanı (RAG)
Kullanıcı bir PDF yükler, soru sorar; sistem dokümandan ilgili bölümleri
bulup Gemini ile cevap üretir. Cevaplar sadece dokümana dayanır.
"""
import os
import re
import numpy as np
import streamlit as st
from pypdf import PdfReader
from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity
from google import genai

# ---------------------------------------------------------------------------
# Sayfa ayarları
# ---------------------------------------------------------------------------
st.set_page_config(page_title="PDF Soru-Cevap Asistanı", page_icon="📄", layout="centered")

# ---------------------------------------------------------------------------
# API anahtarı: önce Streamlit secrets, yoksa .env (lokal geliştirme)
# ---------------------------------------------------------------------------
def api_anahtari_al():
    # Streamlit Cloud'da secrets kullanılır
    try:
        return st.secrets["GEMINI_API_KEY"]
    except Exception:
        pass
    # Lokalde .env kullanılır
    from dotenv import load_dotenv
    load_dotenv()
    return os.getenv("GEMINI_API_KEY")

API_KEY = api_anahtari_al()

# ---------------------------------------------------------------------------
# Embedding modeli (bir kez yüklenir, önbelleğe alınır)
# ---------------------------------------------------------------------------
@st.cache_resource
def model_yukle():
    return SentenceTransformer("paraphrase-multilingual-mpnet-base-v2")

# ---------------------------------------------------------------------------
# Yardımcı fonksiyonlar (notebook'taki mantığın aynısı)
# ---------------------------------------------------------------------------
def pdf_metni_cikar(dosya):
    reader = PdfReader(dosya)
    metin = ""
    for sayfa in reader.pages:
        cikan = sayfa.extract_text()
        if cikan:
            metin += cikan + "\n"
    return metin

def akilli_chunk(metin, hedef_boyut=500, ortusme=100):
    cumleler = re.split(r'(?<=[.!?])\s+', metin)
    chunks = []
    mevcut = ""
    for cumle in cumleler:
        if len(mevcut) + len(cumle) > hedef_boyut and mevcut:
            chunks.append(mevcut.strip())
            mevcut = mevcut[-ortusme:] + " " + cumle
        else:
            mevcut += " " + cumle
    if mevcut.strip():
        chunks.append(mevcut.strip())
    return chunks

def ara(soru, model, parcalar, parca_vektorleri, top_k=4):
    soru_vek = model.encode([soru])
    benzerlikler = cosine_similarity(soru_vek, parca_vektorleri)[0]
    en_iyi = np.argsort(benzerlikler)[::-1][:top_k]
    return [(parcalar[i], benzerlikler[i]) for i in en_iyi]

def cevap_uret(soru, baglam, client):
    prompt = f"""Aşağıda bir dokümandan alınmış bölümler var. Kullanıcının sorusunu SADECE bu bölümlere dayanarak cevapla.

Eğer cevap bu bölümlerde yoksa, "Bu bilgi dokümanda bulunmuyor." de. Kendi bilgini kullanma, uydurma.

DOKÜMAN BÖLÜMLERİ:
{baglam}

SORU: {soru}

CEVAP:"""
    yanit = client.models.generate_content(
        model="gemini-flash-latest",
        contents=prompt
    )
    return yanit.text

# ---------------------------------------------------------------------------
# Başlık
# ---------------------------------------------------------------------------
st.title("📄 PDF Soru-Cevap Asistanı")
st.markdown(
    "Bir PDF yükleyin ve içeriği hakkında soru sorun. Sistem, dokümandan ilgili "
    "bölümleri bulup **yalnızca o bölümlere dayanarak** cevap verir — bilmediğini uydurmaz."
)

# API anahtarı kontrolü
if not API_KEY:
    st.error("Gemini API anahtarı bulunamadı. Yöneticiye başvurun.")
    st.stop()

client = genai.Client(api_key=API_KEY)

st.divider()

# ---------------------------------------------------------------------------
# PDF yükleme
# ---------------------------------------------------------------------------
yuklenen = st.file_uploader("PDF dosyanızı yükleyin", type=["pdf"])

if yuklenen is not None:
    # PDF'i işle (her yeni dosyada bir kez)
    dosya_kimligi = yuklenen.name + str(yuklenen.size)

    if st.session_state.get("islenen_dosya") != dosya_kimligi:
        with st.spinner("Doküman işleniyor (metin çıkarma, parçalama, embedding)..."):
            metin = pdf_metni_cikar(yuklenen)

            if len(metin.strip()) < 50:
                st.error("Bu PDF'ten metin çıkarılamadı. Taranmış (resim) bir PDF olabilir. Metin içeren bir PDF deneyin.")
                st.stop()

            parcalar = akilli_chunk(metin)
            model = model_yukle()
            parca_vektorleri = model.encode(parcalar)

            # Oturumda sakla
            st.session_state["islenen_dosya"] = dosya_kimligi
            st.session_state["parcalar"] = parcalar
            st.session_state["parca_vektorleri"] = parca_vektorleri
            st.session_state["metin_uzunlugu"] = len(metin)

        st.success(f"Doküman hazır! {len(parcalar)} parçaya bölündü, {st.session_state['metin_uzunlugu']:,} karakter işlendi.")

    # Soru sorma alanı
    st.markdown("### Soru sorun")
    soru = st.text_input("Doküman hakkında bir soru yazın:", placeholder="Örn: Bu belgede X konusu nasıl açıklanıyor?")

    if st.button("Cevap al", type="primary"):
        if not soru.strip():
            st.warning("Lütfen bir soru yazın.")
        else:
            model = model_yukle()
            with st.spinner("Cevap hazırlanıyor..."):
                sonuclar = ara(
                    soru, model,
                    st.session_state["parcalar"],
                    st.session_state["parca_vektorleri"],
                    top_k=4
                )
                baglam = "\n\n---\n\n".join([p for p, s in sonuclar])
                cevap = cevap_uret(soru, baglam, client)

            # Cevabı göster
            st.markdown("### Cevap")
            st.write(cevap)

            # Kaynak bölümleri (şeffaflık için)
            with st.expander("Cevabın dayandığı doküman bölümleri"):
                for i, (parca, skor) in enumerate(sonuclar, 1):
                    st.markdown(f"**Bölüm {i}** (benzerlik: {skor:.2f})")
                    st.caption(parca)
else:
    st.info("Başlamak için yukarıdan bir PDF yükleyin.")

# ---------------------------------------------------------------------------
# Alt bilgi
# ---------------------------------------------------------------------------
st.divider()
st.caption(
    "Nasıl çalışır: PDF → metin çıkarma → parçalara bölme → anlamsal embedding "
    "(multilingual-mpnet) → soruya en yakın bölümleri bulma → Gemini ile cevap üretme. "
    "Cevaplar yalnızca yüklenen dokümana dayanır."
)
