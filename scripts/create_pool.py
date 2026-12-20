"""Membuat pool kandidat Top-5 dari tiga metode (BM25, CLIP, Hybrid) + contact sheet untuk penilaian manual.

Sekaligus membuat contact sheet 28 sampel acak (seed=42) untuk pengecekan manual 20-30 caption BLIP.
Jalankan setelah build_index.py:
  python create_pool.py
"""
from __future__ import annotations

import json
import math
from pathlib import Path
import random
import sys
from PIL import Image, ImageDraw, ImageOps

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from search_engine import EVAL_DIR, RANDOM_SEED, SearchEngine, resolve_image_path

QUERIES_PATH = EVAL_DIR / "queries.json"
POOL_JSON_PATH = EVAL_DIR / "pool_candidates.json"
SHEETS_DIR = EVAL_DIR / "sheets"


def render_contact_sheet(
    items: list[dict],
    out_path: Path,
    title: str,
    cols: int = 4,
    thumb_size: tuple[int, int] = (260, 200),
    show_caption: bool = False,
) -> None:
    """Render grid gambar berlabel ID agar mudah dinilai secara visual."""
    rows = max(1, math.ceil(len(items) / cols))
    header_h = 36
    footer_h = 46 if show_caption else 24
    cell_w = thumb_size[0] + 12
    cell_h = thumb_size[1] + footer_h + 8

    canvas = Image.new("RGB", (cols * cell_w + 12, rows * cell_h + header_h + 8), (248, 249, 250))
    draw = ImageDraw.Draw(canvas)
    draw.text((12, 10), title, fill=(20, 20, 20))

    for idx, it in enumerate(items):
        r, c = divmod(idx, cols)
        x0 = 12 + c * cell_w
        y0 = header_h + r * cell_h
        try:
            with Image.open(resolve_image_path(it["path"])) as im:
                thumb = ImageOps.contain(im.convert("RGB"), thumb_size)
        except Exception:
            thumb = Image.new("RGB", thumb_size, (200, 200, 200))

        bg = Image.new("RGB", thumb_size, (235, 235, 235))
        bg.paste(thumb, ((thumb_size[0] - thumb.width) // 2, (thumb_size[1] - thumb.height) // 2))
        canvas.paste(bg, (x0, y0))
        draw.text((x0 + 2, y0 + thumb_size[1] + 4), it["id"], fill=(0, 0, 0))
        if show_caption:
            cap = it.get("caption", "")[:42]
            draw.text((x0 + 2, y0 + thumb_size[1] + 22), cap, fill=(50, 50, 50))

    out_path.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(out_path, format="PNG")


def main() -> None:
    SHEETS_DIR.mkdir(parents=True, exist_ok=True)
    engine = SearchEngine()
    queries = json.loads(QUERIES_PATH.read_text(encoding="utf-8"))

    # 1) Sampel acak 28 gambar untuk pengecekan manual 20-30 caption BLIP
    rng = random.Random(RANDOM_SEED)
    sample_items = rng.sample(engine.items, 28)
    render_contact_sheet(
        sample_items,
        SHEETS_DIR / "blip_manual_check.png",
        "Manual Caption Check (28 Random Images, seed=42)",
        cols=4,
        show_caption=True,
    )
    (SHEETS_DIR / "blip_manual_check.json").write_text(
        json.dumps(sample_items, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    # 2) Pooling top-5 dari ketiga metode per kueri (blind/shuffled agar penilaian adil)
    pools: list[dict] = []
    total_unique = 0
    for q in queries:
        qid = q["qid"]
        qtext = q["query"]
        seen: dict[str, dict] = {}
        sources_by_id: dict[str, list[str]] = {}
        for metode in ("bm25", "clip", "hybrid"):
            res, _ = engine.search(qtext, metode=metode, k=5)
            for item in res:
                doc_id = item["id"]
                if doc_id not in seen:
                    seen[doc_id] = item
                    sources_by_id[doc_id] = []
                sources_by_id[doc_id].append(metode)

        pool_list = list(seen.values())
        rng.shuffle(pool_list)
        total_unique += len(pool_list)

        render_contact_sheet(
            pool_list,
            SHEETS_DIR / f"pool_{qid}.png",
            f"{qid} [{q['category']}]: {qtext} (pool={len(pool_list)})",
            cols=4,
            show_caption=False,
        )

        pools.append(
            {
                "qid": qid,
                "category": q["category"],
                "query": qtext,
                "criteria": q["criteria"],
                "candidates": [
                    {
                        "id": it["id"],
                        "path": it["rel_path"],
                        "caption": it["caption"],
                        "retrieved_by": sources_by_id[it["id"]],
                    }
                    for it in pool_list
                ],
            }
        )

    POOL_JSON_PATH.write_text(json.dumps(pools, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Pool selesai untuk {len(queries)} kueri (total {total_unique} kandidat unik).")
    print(f"Contact sheets tersimpan di: {SHEETS_DIR}")


if __name__ == "__main__":
    main()
