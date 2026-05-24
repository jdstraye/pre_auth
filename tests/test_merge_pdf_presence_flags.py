import pandas as pd
from pathlib import Path
import json

from src.ingest import merge_pdf_features


def test_merge_pdf_presence_flags(tmp_path):
    # Create base DataFrame with two records: one with matching PDF source, one without
    df = pd.DataFrame([
        {"record_id": "r1", "pdf_source": "s1"},
        {"record_id": "r2", "pdf_source": None}
    ])

    # Create a small PDF features CSV that contains presence flags and counts
    csv_path = tmp_path / "pdf_features.csv"
    pdf_rows = [
        {
            "source": "s1",
            "total_factors_count": 3,
            "factor_A_present": 1,
            "factor_B_present": 0
        }
    ]

    pd.DataFrame(pdf_rows).to_csv(csv_path, index=False)

    merged = merge_pdf_features(df, csv_path)

    # For record r1, presence flags should be 1/0 as in CSV
    row1 = merged[merged["record_id"] == "r1"].iloc[0]
    assert int(row1["factor_A_present"]) == 1
    assert int(row1["factor_B_present"]) == 0
    assert int(row1["total_factors_count"]) == 3

    # For record r2 (no matching PDF), presence flags should exist and be 0, counts 0
    row2 = merged[merged["record_id"] == "r2"].iloc[0]
    assert "factor_A_present" in merged.columns
    assert int(row2["factor_A_present"]) == 0
    assert int(row2["total_factors_count"]) == 0
