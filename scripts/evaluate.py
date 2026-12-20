"""Evaluasi baseline (BM25 caption BLIP) vs modern (CLIP FAISS) vs Hybrid RRF.

Menggunakan kueri uji di `eval/queries.json` dan relevance judgement manual di `eval/qrels.json`.
Menghitung:
- P@10, MAP, nDCG@10 (overall & per kategori)
- Uji signifikansi Wilcoxon per kueri (scipy.stats.wilcoxon)
- Latensi rata-rata (ms/kueri) dan ukuran indeks (MB)

Hasil disimpan ke folder `eval/`:
- eval/hasil_evaluasi.csv
- eval/hasil_per_kategori.csv
- eval/hasil_per_kueri.csv
- eval/hasil_wilcoxon.csv
"""
from __future__ import annotations

import csv
import json
from pathlib import Path
import sys
import numpy as np
from scipy.stats import wilcoxon

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from search_engine import EVAL_DIR, SearchEngine

K = 10
QUERIES_PATH = EVAL_DIR / "queries.json"
QRELS_PATH = EVAL_DIR / "qrels.json"


def compute_metrics(ranked_ids: list[str], rel_map: dict[str, int], k: int = K) -> tuple[float, float, float]:
    """Hitung P@k (biner rel>=1), AP (berbasis total relevan pada qrels), dan nDCG@k (graded 0/1/2)."""
    total_rel = sum(1 for r in rel_map.values() if r >= 1)
    if total_rel == 0:
        return 0.0, 0.0, 0.0

    # P@k
    top_k = ranked_ids[:k]
    hits_k = [1 if rel_map.get(doc_id, 0) >= 1 else 0 for doc_id in top_k]
    p_at_k = sum(hits_k) / k

    # Average Precision (AP) atas seluruh ranking yang dikembalikan
    rel_so_far = 0
    precisions = []
    for idx, doc_id in enumerate(ranked_ids, start=1):
        if rel_map.get(doc_id, 0) >= 1:
            rel_so_far += 1
            precisions.append(rel_so_far / idx)
    ap = sum(precisions) / total_rel

    # nDCG@k (graded relevance: 0, 1, 2)
    dcg = sum((2 ** rel_map.get(doc_id, 0) - 1) / np.log2(idx + 2) for idx, doc_id in enumerate(top_k))
    ideal_rels = sorted((r for r in rel_map.values() if r > 0), reverse=True)[:k]
    idcg = sum((2 ** r - 1) / np.log2(idx + 2) for idx, r in enumerate(ideal_rels))
    ndcg = float(dcg / idcg) if idcg > 0 else 0.0
    return p_at_k, ap, ndcg


def safe_wilcoxon(a: list[float], b: list[float]) -> tuple[float, float]:
    """Uji Wilcoxon signed-rank berpasangan; tangani kasus semua selisih bernilai nol."""
    diff = np.array(a) - np.array(b)
    if np.allclose(diff, 0.0):
        return 0.0, 1.0
    stat, p_val = wilcoxon(a, b, zero_method="wilcox")
    return float(stat), float(p_val)


def main() -> None:
    if not QRELS_PATH.exists():
        raise FileNotFoundError("qrels.json belum ada. Selesaikan penilaian manual pooling terlebih dahulu.")

    queries = json.loads(QUERIES_PATH.read_text(encoding="utf-8"))
    qrels: dict[str, dict[str, int]] = json.loads(QRELS_PATH.read_text(encoding="utf-8"))

    engine = SearchEngine()
    metode_ada = ["bm25"] + (["clip", "hybrid"] if engine.punya_clip else [])
    index_mb = round(engine.index_memory_mb(), 2)

    print(f"Korpus: {len(engine.items)} gambar | Kueri: {len(queries)} | Indeks disk: {index_mb:.2f} MB\n")
    print(f"{'Metode':8}{'P@10':>8}{'MAP':>8}{'nDCG@10':>10}{'ms/kueri':>10}{'Indeks(MB)':>12}")

    per_query_rows: list[dict] = []
    summary_rows: list[list] = []
    by_method_scores: dict[str, dict[str, list[float]]] = {}

    for m in metode_ada:
        engine.search("warmup bird", m, 1)
        p10_list, map_list, ndcg_list, lat_list = [], [], [], []
        for q in queries:
            qid = q["qid"]
            rel_map = qrels.get(qid, {})
            hasil, ms = engine.search(q["query"], m, len(engine.items))
            ranked_ids = [h["id"] for h in hasil]
            p10, ap, ndcg = compute_metrics(ranked_ids, rel_map, k=K)

            p10_list.append(p10)
            map_list.append(ap)
            ndcg_list.append(ndcg)
            lat_list.append(ms)
            per_query_rows.append(
                {
                    "qid": qid,
                    "category": q["category"],
                    "query": q["query"],
                    "metode": m,
                    "P@10": round(p10, 4),
                    "MAP": round(ap, 4),
                    "nDCG@10": round(ndcg, 4),
                    "ms": round(ms, 2),
                    "n_rel_qrels": sum(1 for v in rel_map.values() if v >= 1),
                }
            )

        by_method_scores[m] = {"P@10": p10_list, "MAP": map_list, "nDCG@10": ndcg_list}
        mean_p10 = float(np.mean(p10_list))
        mean_map = float(np.mean(map_list))
        mean_ndcg = float(np.mean(ndcg_list))
        mean_ms = float(np.mean(lat_list))
        print(f"{m:8}{mean_p10:8.3f}{mean_map:8.3f}{mean_ndcg:10.3f}{mean_ms:10.1f}{index_mb:12.2f}")
        summary_rows.append(
            [m, round(mean_p10, 4), round(mean_map, 4), round(mean_ndcg, 4), round(mean_ms, 2), index_mb]
        )

    with (EVAL_DIR / "hasil_evaluasi.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["metode", "P@10", "MAP", "nDCG@10", "ms_per_kueri", "index_mb"])
        w.writerows(summary_rows)

    with (EVAL_DIR / "hasil_per_kueri.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(
            f,
            fieldnames=["qid", "category", "query", "metode", "P@10", "MAP", "nDCG@10", "ms", "n_rel_qrels"],
        )
        w.writeheader()
        w.writerows(per_query_rows)

    # Ringkasan per kategori
    kat_rows = []
    categories = sorted({q["category"] for q in queries})
    print("\n--- Per Kategori ---")
    print(f"{'Kategori':20}{'Metode':8}{'P@10':>8}{'MAP':>8}{'nDCG@10':>10}")
    for cat in categories:
        for m in metode_ada:
            sub = [r for r in per_query_rows if r["category"] == cat and r["metode"] == m]
            mp = float(np.mean([r["P@10"] for r in sub]))
            mm = float(np.mean([r["MAP"] for r in sub]))
            mn = float(np.mean([r["nDCG@10"] for r in sub]))
            print(f"{cat:20}{m:8}{mp:8.3f}{mm:8.3f}{mn:10.3f}")
            kat_rows.append([cat, m, round(mp, 4), round(mm, 4), round(mn, 4)])

    with (EVAL_DIR / "hasil_per_kategori.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["kategori", "metode", "P@10", "MAP", "nDCG@10"])
        w.writerows(kat_rows)

    # Uji Wilcoxon berpasangan per kueri
    wil_rows = []
    if len(metode_ada) > 1:
        print("\n--- Uji Wilcoxon Signed-Rank (per kueri, n=24) ---")
        pairs = [("clip", "bm25"), ("hybrid", "bm25"), ("hybrid", "clip")]
        for m1, m2 in pairs:
            if m1 not in by_method_scores or m2 not in by_method_scores:
                continue
            for metric in ("P@10", "MAP", "nDCG@10"):
                stat, p_val = safe_wilcoxon(by_method_scores[m1][metric], by_method_scores[m2][metric])
                sig = "signifikan (p<0.05)" if p_val < 0.05 else "tidak signifikan"
                print(f"{m1} vs {m2} [{metric:7}]: W={stat:6.1f}, p={p_val:.6f} -> {sig}")
                wil_rows.append([f"{m1}_vs_{m2}", metric, round(stat, 2), round(p_val, 6), sig])

    with (EVAL_DIR / "hasil_wilcoxon.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["perbandingan", "metrik", "wilcoxon_W", "p_value", "keterangan"])
        w.writerows(wil_rows)

    print("\nTersimpan di eval/: hasil_evaluasi.csv, hasil_per_kategori.csv, hasil_per_kueri.csv, hasil_wilcoxon.csv")


if __name__ == "__main__":
    main()
