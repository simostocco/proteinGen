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
