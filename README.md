# Mini Search Engine Gambar Burung (CUB-200-2011)

Sistem *Information Retrieval* multimodal untuk pencarian gambar burung berbasis teks (Bahasa Indonesia & Inggris) yang membandingkan baseline leksikal (**BM25** pada caption BLIP), pendekatan neural (**CLIP + FAISS `IndexFlatIP`**), dan gabungan (**Hybrid Reciprocal Rank Fusion**).

## Sumber Data & Alat Bantu AI
* **Dataset**: **CUB-200-2011** (*Caltech-UCSD Birds-200-2011*, Wah et al., 2011) — rujukan Kaggle: [coolerextreme/cub-200-2011](https://www.kaggle.com/datasets/coolerextreme/cub-200-2011) (diakses melalui mirror Parquet publik `efekankavalci/CUB_200_2011`). Dari total 200 spesies burung, diambil **2.000 gambar** secara *stratified* (10 gambar per spesies) dengan `RANDOM_SEED = 42`. Digunakan untuk keperluan akademik/non-komersial.
* **Alat Bantu AI**: Model **BLIP** (`Salesforce/blip-image-captioning-base`) digunakan untuk menghasilkan deskripsi (*caption*) visual otomatis pada seluruh 2.000 gambar secara konsisten. Baseline BM25 hanya mengindeks caption BLIP (bukan nama folder/spesies) agar tidak terjadi kebocoran label (*circular evaluation*).
* **Model & Pustaka Utama**: `rank_bm25`, `sentence-transformers` (`clip-ViT-B-32`), `faiss-cpu` (`IndexFlatIP`), `transformers` (`Salesforce/blip-image-captioning-base`), `streamlit`, `scipy`, `numpy`, `pillow`.

## Struktur Proyek
```text
.
├── app.py                              # Antarmuka web Streamlit
├── search_engine.py                    # Inti IR (BM25 + CLIP + FAISS IndexFlatIP + Hybrid RRF)
├── requirements.txt                    # Daftar dependensi Python
├── README.md
├── .gitignore
├── scripts/
│   ├── prepare_dataset.py              # Ekstrak 2.000 gambar CUB-200-2011 & captioning BLIP
│   ├── build_index.py                  # Bangun index/meta.json (path relatif) & index/faiss.index
│   ├── create_pool.py                  # Pooling top-5 dari 3 metode & render contact sheet
│   └── evaluate.py                     # Hitung P@10, MAP, nDCG@10, Wilcoxon, latensi, ukuran indeks
├── eval/
│   ├── queries.json                    # 24 kueri uji (nama burung, atribut, kombinasi/suasana)
│   ├── qrels.json                      # Penilaian relevansi manual hasil pooling top-5
│   ├── pool_candidates.json            # Kandidat pool top-5 per kueri
│   ├── hasil_evaluasi.csv              # Ringkasan metrik keseluruhan
│   ├── hasil_per_kategori.csv          # Ringkasan metrik per kategori kueri
│   ├── hasil_per_kueri.csv             # Skor terperinci tiap kueri
│   └── hasil_wilcoxon.csv              # Hasil uji Wilcoxon signed-rank berpasangan
├── docs/
│   ├── PANDUAN_FINAL_PROJECT_INFORMATION_RETRIEVAL.pdf
│   ├── manual_caption_check.md         # Hasil cek manual 28 caption BLIP
│   └── ERROR_ANALYSIS.md               # Analisis error 5 kueri & trade-off
├── dataset/
│   ├── images/                         # 2.000 gambar CUB-200-2011 (200 folder spesies)
│   └── metadata.jsonl                  # Path relatif, caption BLIP, dan sumber dataset
├── index/
│   ├── meta.json                       # Metadata terindeks (path relatif)
│   ├── faiss.index                     # Indeks vektor FAISS IndexFlatIP (512-dim)
│   └── index_stats.json                # Parameter & statistik indeks
└── tests/
    └── test_search_engine.py           # Unit test pipeline IR & metrik evaluasi
```

## Justifikasi Parameter
* **BM25 (`k1=1.5`, `b=0.75`)**: parameter standar Robertson-Walker untuk dokumen teks pendek (caption BLIP) agar saturasi frekuensi term dan normalisasi panjang tetap seimbang.
* **CLIP (`clip-ViT-B-32`) + FAISS (`IndexFlatIP`)**: menghasilkan vektor 512-dimensi ter-normalisasi L2 sehingga *inner product* pada `IndexFlatIP` ekuivalen dengan *cosine similarity* eksak.
* **Hybrid RRF (`rrf_k=60`, `w_bm25=0.4`, `w_clip=0.6`)**: konstanta `k=60` meredam dominasi outlier peringkat puncak, dan dokumen dengan skor BM25 = 0 tidak diberi kontribusi RRF BM25 agar urutan indeks acak tidak merusak peringkat visual.
* **Reprodusibilitas**: seluruh sampling korpus, pemecahan seri (*tie-breaker*), dan pengacakan pool menggunakan `RANDOM_SEED = 42`.

## Cara Menjalankan
1. Buat dan aktifkan virtual environment Python 3.11:
   ```bash
   python -m venv venv
   venv\Scripts\activate
   ```
2. Pasang dependensi:
   ```bash
   pip install -r requirements.txt
   ```
3. Siapkan 2.000 gambar CUB-200-2011 dan caption BLIP:
   ```bash
   python scripts/prepare_dataset.py
   ```
4. Bangun indeks BM25 dan FAISS:
   ```bash
   python scripts/build_index.py
   ```
5. Jalankan antarmuka web Streamlit:
   ```bash
   streamlit run app.py
   ```
6. Jalankan evaluasi & unit test:
   ```bash
   python scripts/evaluate.py
   python -m unittest discover -s tests -v
   ```
