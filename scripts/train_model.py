"""Train all checkpoint models from the processed feature table.

Usage:
    python scripts/train_model.py                 # uses data/processed/checkpoint_features.csv.gz
    python scripts/train_model.py --raw "path/to/open"   # rebuild features from raw OULAD first
"""
import argparse
import logging
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from student_success import config, data, reporting, training  # noqa: E402

if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw", help="Folder with raw OULAD CSV files (optional; rebuilds the feature table)")
    ap.add_argument("--weeks", type=int, nargs="*", help="Only train these checkpoint weeks")
    ap.add_argument("--lightgbm", action="store_true",
                    help="Also try LightGBM (needs `pip install lightgbm`; saved models then require it)")
    args = ap.parse_args()

    if args.raw:
        df = data.build_all(Path(args.raw))
        config.PROCESSED_PATH.parent.mkdir(parents=True, exist_ok=True)
        df.to_csv(config.PROCESSED_PATH, index=False, compression="gzip")
    else:
        df = training.load_processed()
    meta = training.train_all(df, weeks=args.weeks, use_lightgbm=args.lightgbm)
    reporting.write_reports(meta)
    print("\nTraining finished. Models saved to", config.MODELS_DIR)
