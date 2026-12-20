# Analisis Error & Trade-off Sistem IR (CUB-200-2011, 2.000 Gambar)

Evaluasi dilakukan pada **24 kueri uji** (*pooling* top-5 dari `bm25`, `clip`, dan `hybrid`; total 270 kandidat dinilai manual secara visual pada `eval/qrels.json`). Ukuran indeks total di disk: **4,54 MB** (`index/meta.json` 0,63 MB + `index/faiss.index` 3,91 MB).

## Ringkasan Perbandingan
| Metode | P@10 | MAP | nDCG@10 | Latensi Rata-rata | Indeks Disk |
|---|---:|---:|---:|---:|---:|
| **BM25 (Caption BLIP)** | 0,446 | 0,478 | 0,526 | 2,01 ms/kueri | 4,54 MB |
| **CLIP (`clip-ViT-B-32` + FAISS)** | 0,542 | 0,645 | 0,684 | 29,18 ms/kueri | 4,54 MB |
| **Hybrid (RRF `k=60`, 0,4/0,6)** | **0,654** | **0,810** | **0,824** | 30,76 ms/kueri | 4,54 MB |

* **Uji Wilcoxon Signed-Rank (`n=24`)**: `hybrid` unggul **signifikan (`p < 0,05`)** atas `bm25` (`P@10 p=0,000600`, `MAP p=0,000010`, `nDCG@10 p=0,000418`) dan atas `clip` (`P@10 p=0,000569`, `MAP p=0,000046`, `nDCG@10 p=0,000588`). Perbandingan `clip vs bm25` mendekati batas signifikansi (`p=0,060–0,089`) karena BM25 terbantu pada beberapa kueri suasana/atribut yang tersurat di caption BLIP.
* **Trade-off Efektivitas vs Efisiensi**: BM25 ~14× lebih cepat (`2,01 ms` vs `29,18–30,76 ms`), namun akurasinya tertinggal jauh pada kueri spesies dan atribut visual. Hybrid menambah overhead hanya ~1,58 ms dibanding CLIP tunggal tetapi menaikkan `MAP` sebesar `+0,165` (`+25,5%` relatif).

---

## Analisis 5 Kueri yang Gagal / Lemah

### 1. `q03` — `"burung camar"` (`bm25_q = "bird gull"`)
* **Skor**: BM25 `P@10=0,000, MAP=0,010, nDCG@10=0,000` vs CLIP `nDCG@10=0,912` & Hybrid `1,000`.
* **Penyebab Kegagalan BM25**:
  1. **Variasi ejaan / typo BLIP**: pada gambar camar yang terdeteksi BLIP (`cub_1829`, `cub_1856`), BLIP menulis `"seagul"` (`'a seagul on a rock'`, `'a seagul on the pier'`) dengan satu `l`, bukan `"gull"` atau `"seagull"`. Pencocokan token eksak BM25 gagal total mengenali padanannya.
  2. **Dominasi kata umum `"bird"`**: karena `"gull"` tidak cocok ke satu pun dokumen, BM25 hanya mengandalkan token `"bird"` dan memunculkan dokumen dengan frekuensi kata `"bird"` tertinggi (`'a bird is eating from a bird feeder'` — semuanya burung pelatuk/warbler/finch).

### 2. `q08` — `"burung raja udang"` (`bm25_q = "bird kingfisher"`)
* **Skor**: BM25 `P@10=0,000, MAP=0,004, nDCG@10=0,000` vs CLIP `MAP=1,000` & Hybrid `1,000`.
* **Penyebab Kegagalan BM25**: Model captioning umum seperti BLIP tidak dilatih untuk taksonomi spesies burung secara detail. Pada seluruh foto *kingfisher* (`cub_1570`, `cub_1063`, `cub_0697`), caption BLIP hanya berisi deskripsi generik seperti `'a bird sitting on a branch in the woods'` atau `'a bird with a long beak sitting on a tree branch'` tanpa kata `"kingfisher"`. Sebaliknya, CLIP mengenali ciri visual khas *kingfisher* (kepala besar berjambul, paruh tebal runcing, warna biru/hijau-oranye) langsung dari embedding citra.

### 3. `q15` — `"burung berwarna hijau"` (`bm25_q = "bird colored green"`)
* **Skor**: BM25 `P@10=0,200, MAP=0,143, nDCG@10=0,279` vs CLIP `MAP=0,860` & Hybrid `nDCG@10=0,993`.
* **Penyebab Kegagalan BM25 (*Attribute–Object Misbinding*)**: BM25 menghitung kecocokan *bag-of-words* tanpa memahami struktur sintaksis warna milik objek mana. Akibatnya, 3 dari 5 peringkat teratas BM25 justru adalah burung berwarna abu-abu atau coklat yang berdiri di atas **benda berwarna hijau**: `cub_1650` (`'a bird is standing on a green table'`), `cub_1394` (`'a bird is standing on a green bowl'`), dan `cub_0783` (`'a bird sitting on top of a green roof'`). CLIP dan Hybrid mampu menyaring warna bulu burung itu sendiri (`Green Jay`, `Spotted Catbird`, `Green Violetear`).

### 4. `q11` — `"burung berparuh panjang"` (`clip_q = "bird beak long"`)
* **Skor**: CLIP `P@10=0,100, MAP=0,239, nDCG@10=0,109` vs BM25 `P@10=0,500, MAP=0,834, nDCG@10=0,961`.
* **Penyebab Kegagalan CLIP**:
  1. **Terjemahan kaku tanpa tata bahasa**: terjemahan kata-per-kata menghasilkan prompt `"a photo of bird beak long"`, bukan frasa alami `"a photo of a bird with a long beak"`.
  2. **Keterbatasan detail anatomi halus pada ViT-B/32**: `clip-ViT-B-32` lebih menonjolkan kesamaan komposisi keseluruhan daripada proporsi panjang paruh, sehingga mengembalikan burung kecil berparuh pendek (`Swainson_Warbler`, `Tennessee_Warbler`, `Barn_Swallow`). Sebaliknya, pada atribut visual yang sangat mencolok seperti paruh panjang albatros/cormorant/kingfisher, BLIP sering menulis frasa eksplisit `'long beak'` sehingga BM25 berjaya.

### 5. `q20` — `"burung membawa ikan di paruhnya"` (`bm25_q = "bird holding fish paruhnya"`)
* **Skor**: CLIP `P@10=0,300, MAP=0,428, nDCG@10=0,486`, BM25 `P@10=0,500, MAP=0,507`, sementara Hybrid melonjak ke `P@10=0,700, MAP=0,899, nDCG@10=0,836`.
* **Penyebab Kegagalan BM25 & CLIP**:
  1. **Imbuhan Bahasa Indonesia (*OOV*)**: kata `"paruhnya"` (berakhiran `-nya`) gagal cocok dengan kamus dasar `"paruh": "beak"`, sehingga menyisakan token OOV `"paruhnya"`. Pada BM25, token `"holding"` + `"bird"` malah mengangkat dokumen salah `cub_1720` (`'a woman holding a bird in her hands'`), ditambah 1 kasus halusinasi BLIP `cub_1679` (`'a bird with a fish in its beak'` padahal paruh kosong).
  2. **Positif palsu visual pada CLIP**: CLIP pada peringkat 3–4 mengambil `cub_0949` (*Ivory Gull* di sebelah bangkai merah di es) dan `cub_0464` (*Albatross* di atas laut) karena asosiasi konteks laut/makanan.
  3. **Keunggulan Hybrid RRF**: penggabungan dua sinyal menyingkirkan baik false-positive leksikal (`cub_1720`) maupun false-positive visual laut (`cub_0949`, `cub_0464`), menempatkan foto asli burung pembawa ikan (`cub_1206`, `cub_0623`, `cub_0898`) di posisi teratas.

## Saran Pengembangan Lanjutan
1. Tambahkan *stemming*/penghapusan klitik Bahasa Indonesia (`-nya`, `-ku`, `-mu`, `ber-`, `me-`) sebelum kamus terjemahan agar kata seperti `"paruhnya"` dan `"berparuh"` selalu terpetakan ke `"beak"`.
2. Gunakan terjemahan berbasis frasa alami untuk prompt CLIP (mis. `"a bird with a long beak"`) atau model CLIP beresolusi lebih tinggi (`ViT-L/14`) untuk atribut morfologi halus.
3. Simpan indeks caption tambahan atau terapkan *query expansion* sinonim burung/warna untuk mengurangi dampak typo captioner (`"seagul"` → `"gull"`).
