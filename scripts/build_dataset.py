"""Build the point-in-time feature tables from the raw OULAD CSV files.

Usage:  python scripts/build_dataset.py --raw "path/to/open"
"""
import argparse
import logging
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from student_success import config, data  # noqa: E402

if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw", required=True, help="Folder containing the OULAD CSV files")
    ap.add_argument("--out", default=str(config.PROCESSED_PATH))
    args = ap.parse_args()
    df = data.build_all(Path(args.raw))
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(args.out, index=False, compression="gzip")
    print(f"Saved {len(df):,} rows to {args.out}")
