from pathlib import Path
import pandas as pd
from sklearn.datasets import fetch_openml

OUT_CSV = Path(__file__).resolve().parent / "creditcard.csv"

def main():
    if OUT_CSV.exists():
        print(f"Dataset already exists: {OUT_CSV} ({OUT_CSV.stat().st_size:,} bytes)")
        return
    print("Downloading Credit Card Fraud dataset from OpenML (data_id=1597)...")
    ds = fetch_openml(data_id=1597, as_frame=True, parser="auto")
    df = ds.frame.copy()
    # Ensure binary integer Class column (0=normal, 1=fraud)
    target_col = df.columns[-1]
    if target_col != "Class":
        df = df.rename(columns={target_col: "Class"})
    df["Class"] = df["Class"].astype(str).str.strip("'\"").astype(int)
    df.to_csv(OUT_CSV, index=False)
    print(f"Saved: {OUT_CSV} ({OUT_CSV.stat().st_size / (1024*1024):.2f} MB)")
    print(f"Shape: {df.shape}")
    print("Columns:", list(df.columns))
    print("Class counts:\n", df["Class"].value_counts())

if __name__ == "__main__":
    main()
