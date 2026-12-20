"""Indexing pipeline.

Pakai:
  python scripts/build_index.py                  (memakai dataset/metadata.jsonl + CLIP + FAISS)
  python scripts/build_index.py --no-clip        (tanpa CLIP, hanya BM25 - untuk tes cepat)
  python scripts/build_index.py --dataset D:\\data\\cub
"""
import argparse
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from search_engine import DATASET_DIR, METADATA_FILE, build_index

ap = argparse.ArgumentParser()
ap.add_argument("--dataset", default=str(DATASET_DIR))
ap.add_argument("--metadata", default=str(METADATA_FILE))
ap.add_argument("--no-clip", action="store_true")
a = ap.parse_args()
build_index(a.dataset, metadata_file=a.metadata, pakai_clip=not a.no_clip)
