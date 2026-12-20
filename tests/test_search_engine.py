"""Unit test komponen inti IR dan metrik evaluasi."""
from __future__ import annotations

import json
from pathlib import Path
import sys
import tempfile
import unittest
import faiss
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
SCRIPTS = ROOT / "scripts"
for p in (ROOT, SCRIPTS):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from evaluate import compute_metrics, safe_wilcoxon
from search_engine import SearchEngine, normalisasi_token, terjemahkan_kueri, tokenize


class TestTextPreprocessing(unittest.TestCase):
    def test_normalisasi_token(self):
        self.assertEqual(normalisasi_token("birds"), "bird")
        self.assertEqual(normalisasi_token("berries"), "berry")
        self.assertEqual(normalisasi_token("branches"), "branch")
        self.assertEqual(normalisasi_token("grass"), "grass")

    def test_tokenize_removes_stopwords_and_normalizes(self):
        tokens = tokenize("A small yellow bird on the branches")
        self.assertEqual(tokens, ["small", "yellow", "bird", "branch"])

    def test_terjemahkan_kueri_bilingual(self):
        bm25_q = terjemahkan_kueri("burung pelatuk di ranting", untuk_clip=False)
        clip_q = terjemahkan_kueri("burung pelatuk di ranting", untuk_clip=True)
        self.assertEqual(bm25_q, "bird woodpecker branch")
        self.assertEqual(clip_q, "bird woodpecker on branch")


class TestSearchEngineAndMetrics(unittest.TestCase):
    def test_bm25_caption_only_and_faiss_search(self):
        with tempfile.TemporaryDirectory() as tmp:
            idx_dir = Path(tmp)
            items = [
                {
                    "id": "cub_0001",
                    "path": "dataset/images/001.Black_footed_Albatross/cub_0001.jpg",
                    "caption": "a white bird flying over ocean waves",
                    "source": "CUB-200-2011",
                    "license": "Academic",
                    "source_url": "",
                },
                {
                    "id": "cub_0002",
                    "path": "dataset/images/017.Cardinal/cub_0002.jpg",
                    "caption": "a red bird perched on a tree branch",
                    "source": "CUB-200-2011",
                    "license": "Academic",
                    "source_url": "",
                },
            ]
            (idx_dir / "meta.json").write_text(json.dumps(items), encoding="utf-8")

            vecs = np.array([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]], dtype=np.float32)
            v_index = faiss.IndexFlatIP(3)
            v_index.add(vecs)
            faiss.write_index(v_index, str(idx_dir / "faiss.index"))

            eng = SearchEngine(index_dir=idx_dir)
            # Kueri "albatross" tidak ada di caption BLIP, maka skor BM25 harus 0
            self.assertTrue(np.allclose(eng.skor_bm25("albatross"), 0.0))

            res, ms = eng.search("burung merah di ranting", metode="bm25", k=2)
            self.assertGreaterEqual(ms, 0.0)
            self.assertEqual(res[0]["id"], "cub_0002")
            self.assertFalse(Path(res[0]["rel_path"]).is_absolute())

    def test_metrics_and_wilcoxon(self):
        ranked = ["d1", "d2", "d3", "d4"]
        qrels = {"d1": 2, "d3": 1, "d5": 2}
        p10, ap, ndcg = compute_metrics(ranked, qrels, k=4)
        self.assertAlmostEqual(p10, 0.5)
        # AP: hits at rank 1 (1/1=1.0) and rank 3 (2/3=0.6667), total_rel=3
        self.assertAlmostEqual(ap, (1.0 + 2 / 3) / 3, places=4)
        self.assertGreater(ndcg, 0.0)
        self.assertLessEqual(ndcg, 1.0)

        stat, p = safe_wilcoxon([0.2, 0.3, 0.4, 0.5], [0.6, 0.7, 0.8, 0.9])
        self.assertGreaterEqual(stat, 0.0)
        self.assertLessEqual(p, 1.0)


if __name__ == "__main__":
    unittest.main()
