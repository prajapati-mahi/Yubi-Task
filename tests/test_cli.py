"""End-to-end tests for CLI JSON/CSV ingestion, bad-bond isolation, and deterministic output."""

import json
from pathlib import Path
import pytest

from bond_engine.cli import main, run_pricing_pipeline


def test_cli_json_deterministic_sorted_output_and_error_isolation(tmp_path: Path) -> None:
    repo_root = Path(__file__).resolve().parents[1]
    input_json = repo_root / "data" / "sample_portfolio.json"
    curve_json = repo_root / "data" / "sample_zero_curve.json"
    demand_csv = repo_root / "data" / "sample_demand.csv"

    out1 = tmp_path / "out1.json"
    out2 = tmp_path / "out2.json"

    rc1 = main([
        "price",
        "--input", str(input_json),
        "--curve", str(curve_json),
        "--demand", str(demand_csv),
        "--output", str(out1),
    ])
    rc2 = main([
        "price",
        "--input", str(input_json),
        "--curve", str(curve_json),
        "--demand", str(demand_csv),
        "--output", str(out2),
    ])

    assert rc1 == 0 and rc2 == 0
    txt1 = out1.read_text(encoding="utf-8")
    txt2 = out2.read_text(encoding="utf-8")
    assert txt1 == txt2

    parsed = json.loads(txt1)
    assert parsed["synthetic"] is True
    assert len(parsed["results"]) == 7
    assert len(parsed["errors"]) == 1
    assert parsed["errors"][0]["bond_id"] == "SYNTH-BAD-ZERO-TIME"
    assert [r["bond_id"] for r in parsed["results"]] == sorted(r["bond_id"] for r in parsed["results"])
    assert parsed["elasticity"]["is_causal"] is False


def test_cli_csv_loading(tmp_path: Path) -> None:
    repo_root = Path(__file__).resolve().parents[1]
    input_csv = repo_root / "data" / "sample_portfolio.csv"
    out_csv = tmp_path / "out_csv.json"

    payload = run_pricing_pipeline(input_path=input_csv, output_path=out_csv, quiet=True)
    assert payload["synthetic"] is True
    assert len(payload["results"]) == 3
    assert len(payload["errors"]) == 0
    assert out_csv.exists()
