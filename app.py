"""Antarmuka pencarian multimodal (CUB-200-2011). Jalankan: streamlit run app.py"""
import csv
from pathlib import Path
import streamlit as st
from search_engine import (
    BASE_DIR,
    BM25_B,
    BM25_K1,
    CLIP_MODEL,
    DATASET_DIR,
    EVAL_DIR,
    HYBRID_W_BM25,
    HYBRID_W_CLIP,
    INDEX_DIR,
    RRF_K,
    SearchEngine,
    build_index,
    terjemahkan_kueri,
)

st.set_page_config(page_title="Mini Search Engine Burung (CUB-200-2011)", layout="wide")
st.title("🐦 Mini Search Engine Gambar Burung — BM25 (BLIP) vs CLIP (FAISS) vs Hybrid")


@st.cache_resource
def muat_engine():
    return SearchEngine(INDEX_DIR)


if not (Path(INDEX_DIR) / "meta.json").exists():
    st.warning(f"Index belum ada. Pastikan dataset sudah disiapkan di '{DATASET_DIR}', lalu bangun index.")
    if st.button("Bangun index sekarang"):
        with st.spinner("Membangun index (bisa beberapa menit)..."):
            try:
                build_index(log=st.write)
                muat_engine.clear()
                st.success("Selesai! Muat ulang halaman (F5).")
            except Exception as e:
                st.error(str(e))
    st.stop()

engine = muat_engine()

with st.sidebar:
    st.header("Pengaturan Pencarian")
    pilihan = {
        "Hybrid (BM25 + CLIP RRF)": "hybrid",
        "Modern (CLIP + FAISS IndexFlatIP)": "clip",
        "Baseline (BM25 pada Caption BLIP)": "bm25",
    }
    nama = st.selectbox("Metode pencarian", list(pilihan))
    k = st.slider("Jumlah hasil (top-k)", 4, 40, 12, step=4)

    st.divider()
    st.subheader("Statistik & Parameter")
    st.caption(f"Total gambar terindeks: **{len(engine.items):,}**")
    st.caption(f"Indeks vektor: **{'FAISS IndexFlatIP' if engine.punya_faiss else 'Tidak tersedia'}**")
    st.caption(f"Ukuran indeks total: **{engine.index_memory_mb():.2f} MB**")
    st.caption(
        f"BM25: `k1={BM25_K1}`, `b={BM25_B}` | "
        f"CLIP: `{CLIP_MODEL}` | "
        f"RRF: `k={RRF_K}` (`w_bm25={HYBRID_W_BM25}`, `w_clip={HYBRID_W_CLIP}`)"
    )
    if not engine.punya_clip:
        st.warning("Indeks FAISS/CLIP tidak tersedia, hanya BM25 yang dapat dipakai.")

tab_cari, tab_eval = st.tabs(["🔍 Pencarian Gambar", "📊 Hasil Evaluasi"])

with tab_cari:
    contoh = [
        "burung pelatuk",
        "burung biru cerah",
        "burung berparuh panjang melengkung",
        "burung terbang di atas laut",
        "burung bertengger di ranting pohon",
        "burung membawa ikan di paruhnya",
    ]
    st.caption("Contoh kueri: " + " · ".join(f"`{c}`" for c in contoh))
    kueri = st.text_input(
        "Masukkan kueri teks (Indonesia atau Inggris)",
        placeholder="contoh: burung kuning kecil bertengger di ranting, burung camar terbang di laut",
    )

    if kueri:
        metode = pilihan[nama]
        if metode != "bm25" and not engine.punya_clip:
            st.info("CLIP/FAISS tidak tersedia, memakai BM25.")
            metode = "bm25"

        terjemahan = terjemahkan_kueri(kueri, untuk_clip=(metode != "bm25"))
        try:
            hasil, ms = engine.search(kueri, metode, k)
        except Exception as e:
            st.error(f"Pencarian gagal: {e}")
            st.stop()

        st.caption(
            f"**{len(hasil)} hasil** | latensi **{ms:.1f} ms** | metode: `{metode}`"
            + (f" | kueri ternormalisasi: `{terjemahan}`" if terjemahan else "")
        )
        kolom = st.columns(4)
        for i, item in enumerate(hasil):
            with kolom[i % 4]:
                st.image(item["path"], use_container_width=True)
                st.markdown(f"**#{i + 1} · Skor `{item['score']:.4f}`** (`{item['id']}`)")
                st.caption(f"Caption BLIP: {item['caption']}")
                st.caption(f"Sumber: {item['source']}")

with tab_eval:
    eval_csv = EVAL_DIR / "hasil_evaluasi.csv"
    kat_csv = EVAL_DIR / "hasil_per_kategori.csv"
    if eval_csv.exists():
        st.subheader("Perbandingan Keseluruhan (Evaluasi Pooling Top-5)")
        with eval_csv.open(encoding="utf-8") as f:
            st.dataframe(list(csv.DictReader(f)), use_container_width=True)
    else:
        st.info("Belum ada `eval/hasil_evaluasi.csv`. Jalankan `python scripts/evaluate.py` terlebih dahulu.")

    if kat_csv.exists():
        st.subheader("Performa per Kategori Kueri")
        with kat_csv.open(encoding="utf-8") as f:
            st.dataframe(list(csv.DictReader(f)), use_container_width=True)
