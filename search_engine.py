"""
INTI MINI SEARCH ENGINE GAMBAR MULTIMODAL (CUB-200-2011)
Pipeline:
  1. Konfigurasi & parameter terjustifikasi (BM25 k1/b, CLIP, FAISS IndexFlatIP, RRF)
  2. Praproses teks (tokenisasi, normalisasi morfologi ringan, terjemahan ID->EN)
  3. Indexing caption BLIP (BM25Okapi) + embedding visual (CLIP + FAISS IndexFlatIP)
  4. Searching (BM25, CLIP via FAISS, Hybrid Reciprocal Rank Fusion)
"""
from __future__ import annotations

import json
import os
import re
import time
from pathlib import Path
import numpy as np

# ============ 1. KONFIGURASI & PARAMETER ============
BASE_DIR = Path(__file__).resolve().parent
DATASET_DIR = BASE_DIR / "dataset"
METADATA_FILE = DATASET_DIR / "metadata.jsonl"
INDEX_DIR = BASE_DIR / "index"
EVAL_DIR = BASE_DIR / "eval"

CLIP_MODEL = "clip-ViT-B-32"     # encoder multimodal ViT-B/32 (512-dim, L2-normalized)
BM25_K1 = 1.5                    # saturasi TF standar untuk caption pendek BLIP
BM25_B = 0.75                    # normalisasi panjang dokumen standar BM25
RRF_K = 60                       # konstanta RRF (Cormack et al., 2009)
HYBRID_W_BM25 = 0.4              # bobot peringkat leksikal pada hybrid
HYBRID_W_CLIP = 0.6              # bobot peringkat semantik visual pada hybrid
RANDOM_SEED = 42

IMAGE_EXT = (".jpg", ".jpeg", ".png", ".webp", ".bmp")

FRASA_ID_KE_EN = {
    "burung hantu": "owl",
    "raja udang": "kingfisher",
    "merah muda": "pink",
    "abu abu": "gray",
    "musim dingin": "winter snow",
    "tepi pantai": "beach shore",
    "latar belakang": "background",
    "warna warni": "colorful",
}

BURUNG_ID_KE_EN = {
    "burung": "bird",
    "bebek": "duck",
    "itik": "duck",
    "pelikan": "pelican",
    "camar": "gull",
    "elang": "hawk",
    "gagak": "crow",
    "pelatuk": "woodpecker",
    "kolibri": "hummingbird",
    "gereja": "sparrow",
    "pipit": "sparrow",
    "bangau": "heron",
    "angsa": "swan",
    "kardinal": "cardinal",
    "albatross": "albatross",
    "merpati": "pigeon",
    "walet": "swallow",
    "layang": "swallow",
    "kutilang": "thrasher",
    "kenari": "warbler",
}

ATRIBUT_KONTEKS = {
    "merah": "red",
    "kuning": "yellow",
    "biru": "blue",
    "hijau": "green",
    "hitam": "black",
    "putih": "white",
    "coklat": "brown",
    "cokelat": "brown",
    "oranye": "orange",
    "jingga": "orange",
    "ungu": "purple",
    "abu": "gray",
    "cerah": "bright",
    "gelap": "dark",
    "tua": "dark",
    "berwarna": "colored",
    "bergaris": "striped",
    "bintik": "spotted",
    "paruh": "beak",
    "berparuh": "beak",
    "sayap": "wing",
    "bersayap": "wings",
    "ekor": "tail",
    "bulu": "feathers",
    "kepala": "head",
    "leher": "neck",
    "dada": "chest",
    "perut": "belly",
    "kaki": "legs",
    "mata": "eye",
    "jambul": "crest",
    "berjambul": "crested",
    "mahkota": "crown",
    "panjang": "long",
    "pendek": "short",
    "melengkung": "curved",
    "tajam": "sharp",
    "kecil": "small",
    "besar": "large",
    "mungil": "tiny",
    "terbang": "flying",
    "bertengger": "perched",
    "hinggap": "perched",
    "berenang": "swimming",
    "berdiri": "standing",
    "duduk": "sitting",
    "makan": "eating",
    "memakan": "eating",
    "membawa": "holding",
    "menangkap": "catching",
    "menempel": "clinging",
    "membuka": "open",
    "ranting": "branch",
    "dahan": "branch",
    "cabang": "branch",
    "pohon": "tree",
    "batang": "trunk",
    "daun": "leaf",
    "dedaunan": "leaves",
    "hutan": "forest",
    "kebun": "garden",
    "semak": "bush",
    "bunga": "flower",
    "rumput": "grass",
    "rerumputan": "grass",
    "tanah": "ground",
    "pasir": "sand",
    "batu": "rock",
    "karang": "rock",
    "pantai": "beach",
    "air": "water",
    "danau": "lake",
    "kolam": "pond",
    "sungai": "river",
    "laut": "ocean",
    "samudra": "ocean",
    "ombak": "waves",
    "salju": "snow",
    "es": "ice",
    "langit": "sky",
    "awan": "clouds",
    "kawat": "wire",
    "pagar": "fence",
    "tiang": "post",
    "kayu": "wood",
    "ikan": "fish",
    "serangga": "insect",
    "biji": "seed",
    "dua": "two",
    "sepasang": "pair",
    "kelompok": "group",
    "latar": "background",
    "kabur": "blurry",
    "dekat": "close",
    "suasana": "scene",
    "alam": "nature",
    "liar": "wild",
    "atas": "above",
    "bawah": "under",
}

PREPOSISI_CLIP = {
    "di": "on",
    "pada": "on",
    "ke": "to",
    "dari": "from",
    "dengan": "with",
    "dan": "and",
    "atau": "or",
    "antara": "among",
    "sedang": "",
    "yang": "",
    "untuk": "for",
}

ID_KE_EN = {**BURUNG_ID_KE_EN, **ATRIBUT_KONTEKS}
STOPWORD = {
    "yang", "dan", "di", "ke", "dari", "dengan", "pada", "untuk", "atau", "sedang", "antara",
    "a", "an", "the", "of", "and", "or", "in", "on", "at", "to", "with", "is", "are",
    "it", "its", "by", "from", "as", "over", "into", "near", "next", "top", "there",
}


# ============ 2. PRAPROSES TEKS ============
def normalisasi_token(kata: str) -> str:
    """Normalisasi jamak->tunggal sederhana bahasa Inggris tanpa korpus eksternal."""
    if len(kata) <= 3 or kata.endswith(("ss", "us", "is")):
        return kata
    if kata.endswith("ies") and len(kata) > 4:
        return kata[:-3] + "y"
    if kata.endswith("oes") and len(kata) > 4:
        return kata[:-2]
    if kata.endswith(("ches", "shes", "xes", "zes")) and len(kata) > 4:
        return kata[:-2]
    if kata.endswith("s"):
        return kata[:-1]
    return kata


def tokenize(teks: str) -> list[str]:
    """lowercase -> ambil token alfanumerik -> buang stopword -> normalisasi token."""
    kata = re.findall(r"[a-z0-9]+", teks.lower())
    return [normalisasi_token(k) for k in kata if k not in STOPWORD]


def terjemahkan_kueri(kueri: str, untuk_clip: bool = False) -> str:
    """Terjemahkan kueri Indonesia -> Inggris secara adil untuk BM25 dan CLIP."""
    teks = kueri.lower()
    for frasa, eng in FRASA_ID_KE_EN.items():
        teks = re.sub(rf"\b{re.escape(frasa)}\b", eng, teks)
    kata = re.findall(r"[a-z0-9]+", teks)
    if untuk_clip:
        kamus = {**ID_KE_EN, **PREPOSISI_CLIP}
        hasil = [kamus.get(k, k) for k in kata]
        return " ".join(h for h in hasil if h)
    hasil = [ID_KE_EN.get(k, k) for k in kata if k not in STOPWORD]
    return " ".join(hasil)


# ============ 3. INDEXING ============
def _muat_item_dari_metadata(metadata_path: Path) -> list[dict]:
    items: list[dict] = []
    with metadata_path.open(encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            rec = json.loads(line)
            items.append(
                {
                    "id": rec["id"],
                    "path": rec["path"],
                    "caption": rec["caption"],
                    "source": rec.get("source", "CUB-200-2011"),
                    "license": rec.get("license", "Academic Research"),
                    "source_url": rec.get("source_url", ""),
                }
            )
    return items


def _scan_folder_fallback(dataset_dir: Path) -> list[dict]:
    """Fallback jika pengguna menunjuk folder gambar tanpa metadata.jsonl."""
    items: list[dict] = []
    idx = 0
    for folder, _, files in os.walk(dataset_dir):
        for fname in sorted(files):
            if fname.lower().endswith(IMAGE_EXT):
                idx += 1
                full = Path(folder) / fname
                try:
                    rel = full.resolve().relative_to(BASE_DIR).as_posix()
                except ValueError:
                    rel = full.as_posix()
                items.append(
                    {
                        "id": f"local_{idx:04d}",
                        "path": rel,
                        "caption": Path(fname).stem.replace("_", " ").lower(),
                        "source": "Folder Lokal",
                        "license": "Lokal",
                        "source_url": "",
                    }
                )
    return items


def resolve_image_path(path_str: str) -> str:
    """Ubah path relatif terhadap BASE_DIR menjadi path absolut yang valid di mesin ini."""
    p = Path(path_str)
    if p.is_absolute():
        return str(p)
    return str((BASE_DIR / p).resolve())


def build_index(
    dataset_dir: str | Path = DATASET_DIR,
    index_dir: str | Path = INDEX_DIR,
    metadata_file: str | Path | None = METADATA_FILE,
    pakai_clip: bool = True,
    log=print,
) -> int:
    dataset_path = Path(dataset_dir)
    index_path = Path(index_dir)

    if metadata_file is not None and Path(metadata_file).exists() and dataset_path.resolve() == DATASET_DIR.resolve():
        raw_items = _muat_item_dari_metadata(Path(metadata_file))
        log(f"Memuat {len(raw_items)} item beserta caption BLIP dari {metadata_file}.")
    else:
        raw_items = _scan_folder_fallback(dataset_path)
        log(f"Ditemukan {len(raw_items)} gambar dari {dataset_path}.")

    if not raw_items:
        raise FileNotFoundError(
            f"Tidak ada gambar di '{dataset_path}'. Jalankan prepare_dataset.py terlebih dahulu."
        )

    embeddings = None
    valid_items = raw_items
    if pakai_clip:
        try:
            import faiss
            from PIL import Image
            from sentence_transformers import SentenceTransformer

            log(f"Memuat model {CLIP_MODEL}...")
            model = SentenceTransformer(CLIP_MODEL)
            vektor, valid_items = [], []
            for i in range(0, len(raw_items), 32):
                batch_imgs, batch_meta = [], []
                for it in raw_items[i : i + 32]:
                    abs_p = resolve_image_path(it["path"])
                    try:
                        with Image.open(abs_p) as im:
                            batch_imgs.append(im.convert("RGB"))
                        batch_meta.append(it)
                    except Exception:
                        log(f"  lewati file rusak: {abs_p}")
                if batch_imgs:
                    emb = model.encode(
                        batch_imgs,
                        normalize_embeddings=True,
                        show_progress_bar=False,
                    )
                    vektor.append(np.asarray(emb, dtype=np.float32))
                    valid_items.extend(batch_meta)
                if (i + 32) % 320 == 0 or i + 32 >= len(raw_items):
                    log(f"  embedding {min(i + 32, len(raw_items))}/{len(raw_items)}")
            embeddings = np.vstack(vektor).astype(np.float32)
        except Exception as e:
            log(f"[PERINGATAN] CLIP/FAISS gagal ({type(e).__name__}: {e}).")
            log("Index dibuat tanpa CLIP -> hanya BM25 yang tersedia.")
            embeddings = None
            valid_items = raw_items

    index_path.mkdir(parents=True, exist_ok=True)
    meta_out = index_path / "meta.json"
    with meta_out.open("w", encoding="utf-8") as f:
        json.dump(valid_items, f, ensure_ascii=False)

    faiss_file = index_path / "faiss.index"
    emb_file = index_path / "embeddings.npy"
    if embeddings is not None:
        import faiss

        v_index = faiss.IndexFlatIP(embeddings.shape[1])
        v_index.add(embeddings)
        faiss.write_index(v_index, str(faiss_file))
        if emb_file.exists():
            emb_file.unlink()
        log(f"Indeks vektor FAISS (IndexFlatIP, dim={embeddings.shape[1]}) tersimpan.")
    else:
        for stale in (faiss_file, emb_file):
            if stale.exists():
                stale.unlink()

    stats = {
        "total_items": len(valid_items),
        "clip_model": CLIP_MODEL if embeddings is not None else None,
        "embedding_dim": int(embeddings.shape[1]) if embeddings is not None else 0,
        "vector_index": "faiss.IndexFlatIP" if embeddings is not None else None,
        "bm25_k1": BM25_K1,
        "bm25_b": BM25_B,
        "rrf_k": RRF_K,
        "hybrid_weights": {"bm25": HYBRID_W_BM25, "clip": HYBRID_W_CLIP},
        "random_seed": RANDOM_SEED,
    }
    (index_path / "index_stats.json").write_text(
        json.dumps(stats, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    log(f"Selesai membangun index: {len(valid_items)} gambar.")
    return len(valid_items)


# ============ 4. SEARCHING ============
class SearchEngine:
    METODE = ("bm25", "clip", "hybrid")

    def __init__(
        self,
        index_dir: str | Path = INDEX_DIR,
        k1: float = BM25_K1,
        b: float = BM25_B,
    ):
        from rank_bm25 import BM25Okapi

        self.index_dir = Path(index_dir)
        with (self.index_dir / "meta.json").open(encoding="utf-8") as f:
            self.items: list[dict] = json.load(f)

        self.ids = [it["id"] for it in self.items]
        self.captions = [it["caption"] for it in self.items]
        # BM25 diindeks murni dari caption BLIP, bukan nama folder/label
        self.bm25 = BM25Okapi([tokenize(c) for c in self.captions], k1=k1, b=b)

        rng = np.random.default_rng(RANDOM_SEED)
        self._tie_break = rng.permutation(len(self.items))

        faiss_file = self.index_dir / "faiss.index"
        self.faiss_index = None
        if faiss_file.exists():
            import faiss

            self.faiss_index = faiss.read_index(str(faiss_file))
        self._model = None

    @property
    def punya_clip(self) -> bool:
        return self.faiss_index is not None

    @property
    def punya_faiss(self) -> bool:
        return self.faiss_index is not None

    def index_memory_mb(self) -> float:
        """Ukuran berkas indeks (meta.json + faiss.index) dalam MB."""
        total = 0
        for name in ("meta.json", "faiss.index"):
            p = self.index_dir / name
            if p.exists():
                total += p.stat().st_size
        return total / (1024 * 1024)

    def _query_tokens_bm25(self, kueri: str) -> list[str]:
        gabung = tokenize(kueri) + tokenize(terjemahkan_kueri(kueri, untuk_clip=False))
        return list(dict.fromkeys(gabung))

    def skor_bm25(self, kueri: str) -> np.ndarray:
        tokens = self._query_tokens_bm25(kueri)
        if not tokens:
            return np.zeros(len(self.items), dtype=np.float64)
        return np.asarray(self.bm25.get_scores(tokens), dtype=np.float64)

    def skor_clip(self, kueri: str) -> np.ndarray:
        if self.faiss_index is None:
            raise RuntimeError("Indeks FAISS belum ada. Jalankan: python build_index.py")
        if self._model is None:
            from sentence_transformers import SentenceTransformer

            self._model = SentenceTransformer(CLIP_MODEL)
        teks_en = terjemahkan_kueri(kueri, untuk_clip=True) or kueri.strip()
        prompt = f"a photo of {teks_en}"
        q = np.asarray(
            self._model.encode([prompt], normalize_embeddings=True),
            dtype=np.float32,
        )
        sims, idxs = self.faiss_index.search(q, len(self.items))
        skor = np.empty(len(self.items), dtype=np.float64)
        skor[idxs[0]] = sims[0]
        return skor

    def _peringkat(self, skor: np.ndarray) -> np.ndarray:
        urutan = np.lexsort((self._tie_break, -skor))
        r = np.empty(len(skor), dtype=int)
        r[urutan] = np.arange(1, len(skor) + 1)
        return r

    def search(
        self,
        kueri: str,
        metode: str = "hybrid",
        k: int = 12,
        rrf_k: int = RRF_K,
        w_bm25: float = HYBRID_W_BM25,
        w_clip: float = HYBRID_W_CLIP,
    ) -> tuple[list[dict], float]:
        t0 = time.perf_counter()
        if metode == "bm25":
            skor = self.skor_bm25(kueri)
        elif metode == "clip":
            skor = self.skor_clip(kueri)
        elif metode == "hybrid":
            s_bm25 = self.skor_bm25(kueri)
            s_clip = self.skor_clip(kueri)
            rank_bm25 = self._peringkat(s_bm25)
            rank_clip = self._peringkat(s_clip)
            rrf_bm25 = np.where(s_bm25 > 0, w_bm25 / (rrf_k + rank_bm25), 0.0)
            rrf_clip = w_clip / (rrf_k + rank_clip)
            skor = rrf_bm25 + rrf_clip
        else:
            raise ValueError(f"Metode tidak dikenal: {metode}")

        top = np.lexsort((self._tie_break, -skor))[:k]
        ms = (time.perf_counter() - t0) * 1000
        hasil = []
        for i in top:
            it = self.items[i]
            hasil.append(
                {
                    "id": it["id"],
                    "path": resolve_image_path(it["path"]),
                    "rel_path": it["path"],
                    "caption": it["caption"],
                    "source": it.get("source", ""),
                    "license": it.get("license", ""),
                    "source_url": it.get("source_url", ""),
                    "score": float(skor[i]),
                }
            )
        return hasil, ms
