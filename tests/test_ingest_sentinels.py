import json
from pathlib import Path
import pandas as pd
from src.ingest import parse_json


def test_parse_json_adds_sentinels(tmp_path):
    # Minimal schema containing a couple of source columns
    schema = [
        {"name": "record_id"},
        {"name": "user_initials"},
        {"name": "DebtToIncome"},
        {"name": "pdf_source"},
        {"name": "AutomaticFinancing_Score"},
        {"name": "Some_String_Feature"}
    ]

    data = {"data": [{"record_id": "r1", "user_initials": "U1", "prefi_data": {"Offers": []}, "credit_summary_pdf_url": None}]}
    p = tmp_path / "sample.json"
    p.write_text(json.dumps(data))

    df = parse_json(p, schema)

    # Numeric sentinel should be present and equal to -1 (int dtype)
    assert "AutomaticFinancing_Score" in df.columns
    assert int(df.loc[0, "AutomaticFinancing_Score"]) == -1
    assert df["AutomaticFinancing_Score"].dtype.kind in ("i", "u", "f")

    # String sentinel should be present and equal to 'NA'
    assert "Some_String_Feature" in df.columns
    assert str(df.loc[0, "Some_String_Feature"]) == "NA"
