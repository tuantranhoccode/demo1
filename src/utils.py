import os
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent
DATA_RAW_DIR = ROOT_DIR / "data" / "raw"
OUTPUT_TABLEAU_DIR = ROOT_DIR / "output" / "tableau"
OUTPUT_FORECASTING_DIR = ROOT_DIR / "output" / "forecasting"

# Aliases used across the codebase
DATA_PROCESSED_DIR = OUTPUT_TABLEAU_DIR
OUTPUTS_DIR = OUTPUT_FORECASTING_DIR


def save_csv(df, name, output_dir=None):
    out = Path(output_dir) if output_dir else OUTPUT_TABLEAU_DIR
    out.mkdir(parents=True, exist_ok=True)
    path = out / name
    df.to_csv(path, index=False)
    size_mb = os.path.getsize(path) / 1024 / 1024
    print(f"  → {name}: {df.shape[0]:,} rows × {df.shape[1]} cols ({size_mb:.1f} MB)")
    return path
