import hashlib
import json
import subprocess
import sys
from pathlib import Path

import pytest


def test_archived_e012():
    script = Path(__file__).resolve().parents[1] / "examples/historical_e012/reaggregate.py"
    result = json.loads(subprocess.check_output([sys.executable, str(script)]))
    expected = {
        "primary_05000": (2.880229, 2.868305, -0.014475),
        "primary_10000": (2.894097, 2.876744, -0.000607),
        "independent_05000": (2.889330, 2.872969, -0.007276),
        "independent_10000": (2.904614, 2.882068, 0.008007),
    }
    assert result.keys() == expected.keys()
    for key, values in expected.items():
        row = result[key]
        assert row["identities"] == 2048
        assert (row["equal_protein_ce"], row["pooled_token_ce"], row["equal_protein_ce_minus_bigram"]) == pytest.approx(
            values, abs=1e-6
        )


def test_changed_score_file_is_rejected(tmp_path):
    from examples.historical_e012.reaggregate import ROOT, reaggregate

    manifest = (ROOT / "sources.json").read_text()
    (tmp_path / "sources.json").write_text(manifest)
    key = next(iter(json.loads(manifest)))
    (tmp_path / f"{key}.csv").write_text("truncated")
    with pytest.raises(ValueError, match="checksum"):
        reaggregate(tmp_path)


def test_missing_panel_is_rejected(tmp_path):
    from examples.historical_e012.reaggregate import reaggregate

    (tmp_path / "sources.json").write_text("{}")
    with pytest.raises(ValueError, match="four"):
        reaggregate(tmp_path)


def test_wrong_score_columns_are_rejected(tmp_path):
    from examples.historical_e012.reaggregate import ROOT, reaggregate

    records = json.loads((ROOT / "sources.json").read_text())
    key = next(iter(records))
    data = b"length,normal,loss_sum,wrong\n"
    records[key]["csv_sha256"] = hashlib.sha256(data).hexdigest()
    (tmp_path / "sources.json").write_text(json.dumps(records))
    (tmp_path / f"{key}.csv").write_bytes(data)
    with pytest.raises(ValueError, match="columns"):
        reaggregate(tmp_path)
