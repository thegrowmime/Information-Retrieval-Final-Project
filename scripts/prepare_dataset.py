"""Persiapan dataset CUB-200-2011 (2.000 gambar) + caption otomatis BLIP.

Sumber dataset:
- Kaggle mirror yang dipilih pengguna: https://www.kaggle.com/datasets/coolerextreme/cub-200-2011
- Distribusi publik terstruktur (identik dengan CUB-200-2011 train split, 200 spesies):
  HuggingFace `efekankavalci/CUB_200_2011` (Wah et al., 2011, Caltech-UCSD Birds-200-2011).

Pipeline:
1. Mengunduh shard parquet `train` CUB-200-2011 dan mengambil 2.000 gambar secara
   stratified (10 gambar per spesies dari 200 spesies, RANDOM_SEED=42).
2. Menyimpan gambar ke `dataset/images/<nama_spesies>/cub_XXXX.jpg`.
3. Menghasilkan caption visual otomatis untuk seluruh 2.000 gambar menggunakan
   `Salesforce/blip-image-captioning-base` (dengan checkpoint bertahap).
4. Menulis `dataset/metadata.jsonl` berisi path relatif, caption BLIP, dan sumber.

Jalankan:
  python prepare_dataset.py
  python prepare_dataset.py --extract-only
"""
from __future__ import annotations

import argparse
from io import BytesIO
import json
import os
import shutil
from pathlib import Path
import random
from PIL import Image

RANDOM_SEED = 42
TARGET_TOTAL = 2000
BASE_DIR = Path(__file__).resolve().parent.parent
DATASET_DIR = BASE_DIR / "dataset"
IMAGES_DIR = DATASET_DIR / "images"
METADATA_PATH = DATASET_DIR / "metadata.jsonl"
BLIP_CACHE_PATH = DATASET_DIR / "blip_captions_cache.json"
BLIP_MODEL = "Salesforce/blip-image-captioning-base"
DATASET_REPO = "efekankavalci/CUB_200_2011"
KAGGLE_SOURCE_URL = "https://www.kaggle.com/datasets/coolerextreme/cub-200-2011"


def extract_cub_2000(target_total: int = TARGET_TOTAL, seed: int = RANDOM_SEED) -> list[dict]:
    """Unduh CUB-200-2011 dan ekstrak tepat `target_total` gambar secara stratified."""
    import pandas as pd
    from datasets import load_dataset
    from huggingface_hub import hf_hub_download

    if METADATA_PATH.exists():
        existing = [json.loads(line) for line in METADATA_PATH.open(encoding="utf-8") if line.strip()]
        if len(existing) == target_total and all((BASE_DIR / r["path"]).exists() for r in existing):
            print(f"Dataset CUB-200-2011 ({len(existing)} gambar) sudah lengkap di {IMAGES_DIR}.")
            return existing

    print("Mengunduh shard train CUB-200-2011 dari HuggingFace mirror...")
    shard0 = hf_hub_download(DATASET_REPO, "data/train-00000-of-00002.parquet", repo_type="dataset")
    shard1 = hf_hub_download(DATASET_REPO, "data/train-00001-of-00002.parquet", repo_type="dataset")

    ds = load_dataset("parquet", data_files=[shard0, shard1], split="train")
    label_names = ds.features["label"].names if hasattr(ds.features["label"], "names") else None

    # Kelompokkan indeks berdasarkan label (0..199) untuk sampling berimbang
    by_label: dict[int, list[int]] = {}
    for idx, lbl in enumerate(ds["label"]):
        by_label.setdefault(int(lbl), []).append(idx)

    rng = random.Random(seed)
    per_class = target_total // len(by_label)
    chosen: list[int] = []
    leftover: list[int] = []

    for lbl in sorted(by_label):
        pool = list(by_label[lbl])
        rng.shuffle(pool)
        take = pool[:per_class]
        chosen.extend(take)
        leftover.extend(pool[per_class:])

    if len(chosen) < target_total:
        rng.shuffle(leftover)
        chosen.extend(leftover[: target_total - len(chosen)])

    chosen = chosen[:target_total]
    rng.shuffle(chosen)

    # Hapus korpus buah lama setelah shard CUB-200-2011 berhasil dimuat
    if IMAGES_DIR.exists():
        shutil.rmtree(IMAGES_DIR)
    IMAGES_DIR.mkdir(parents=True, exist_ok=True)

    records: list[dict] = []
    for i, row_idx in enumerate(chosen, start=1):
        row = ds[row_idx]
        lbl_id = int(row["label"])
        lbl_raw = label_names[lbl_id] if label_names else f"species_{lbl_id:03d}"
        folder_name = lbl_raw.replace(" ", "_")
        out_folder = IMAGES_DIR / folder_name
        out_folder.mkdir(parents=True, exist_ok=True)

        out_file = out_folder / f"cub_{i:04d}.jpg"
        img = row["image"]
        if not isinstance(img, Image.Image):
            img = Image.open(BytesIO(img["bytes"]))
        img.convert("RGB").save(out_file, format="JPEG", quality=92)

        records.append(
            {
                "id": f"cub_{i:04d}",
                "path": out_file.relative_to(BASE_DIR).as_posix(),
                "species_label": lbl_raw,
                "caption": "",
                "source": "CUB-200-2011 (Caltech-UCSD Birds-200-2011)",
                "license": "Academic / Non-Commercial Research (CUB-200-2011)",
                "source_url": KAGGLE_SOURCE_URL,
            }
        )
        if i % 250 == 0 or i == len(chosen):
            print(f"  ekstrak gambar {i}/{target_total}")

    with METADATA_PATH.open("w", encoding="utf-8") as f:
        for rec in records:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
    print(f"Berhasil menyimpan {len(records)} gambar CUB-200-2011 ke {IMAGES_DIR}.")
    return records


def generate_blip_captions(records: list[dict], batch_size: int = 16) -> list[dict]:
    """Hasilkan caption BLIP untuk seluruh gambar dengan checkpoint tiap batch."""
    cache: dict[str, str] = {r["id"]: r["caption"] for r in records if r.get("caption")}
    if BLIP_CACHE_PATH.exists():
        cache.update(json.loads(BLIP_CACHE_PATH.read_text(encoding="utf-8")))

    missing = [r for r in records if not cache.get(r["id"])]
    if missing:
        import torch
        from transformers import BlipForConditionalGeneration, BlipProcessor

        print(f"Memuat {BLIP_MODEL} untuk captioning {len(missing)} gambar (total {len(records)})...")
        processor = BlipProcessor.from_pretrained(BLIP_MODEL)
        model = BlipForConditionalGeneration.from_pretrained(BLIP_MODEL)
        model.eval()

        for start in range(0, len(missing), batch_size):
            batch = missing[start : start + batch_size]
            imgs = []
            for rec in batch:
                with Image.open(BASE_DIR / rec["path"]) as im:
                    imgs.append(im.convert("RGB"))
            with torch.inference_mode():
                inputs = processor(images=imgs, return_tensors="pt")
                out = model.generate(
                    **inputs,
                    max_new_tokens=24,
                    num_beams=1,
                    no_repeat_ngram_size=3,
                )
                caps = processor.batch_decode(out, skip_special_tokens=True)
            for rec, cap in zip(batch, caps):
                cache[rec["id"]] = " ".join(cap.strip().split())
            BLIP_CACHE_PATH.write_text(
                json.dumps(cache, ensure_ascii=False, indent=2), encoding="utf-8"
            )
            done = len(records) - len(missing) + min(start + batch_size, len(missing))
            print(f"  BLIP caption {done}/{len(records)}")
    else:
        print(f"Semua {len(records)} caption BLIP sudah tersedia di cache.")

    for rec in records:
        rec["caption"] = cache[rec["id"]]

    with METADATA_PATH.open("w", encoding="utf-8") as f:
        for rec in records:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
    print(f"Selesai menulis {len(records)} caption BLIP ke {METADATA_PATH}.")
    return records


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--total", type=int, default=TARGET_TOTAL)
    ap.add_argument("--seed", type=int, default=RANDOM_SEED)
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--extract-only", action="store_true")
    args = ap.parse_args()

    recs = extract_cub_2000(target_total=args.total, seed=args.seed)
    if not args.extract_only:
        generate_blip_captions(recs, batch_size=args.batch_size)
