import json
import sys

import pytest

from protein_distance_diffusion.evaluation.geometry_cli import main


@pytest.mark.parametrize("content", ["1,2,3\n1,2,3", "0,nan\nnan,0", "bad", None])
def test_matrix_input_errors(tmp_path, monkeypatch, capsys, content):
    path = tmp_path / "input.csv"
    if content:
        path.write_text(content)
    monkeypatch.setattr(sys, "argv", ["proteingen-geometry", str(path)])
    with pytest.raises(SystemExit) as exc:
        main()
    assert exc.value.code == 2
    assert "error:" in capsys.readouterr().err


def test_inconsistent_matrix_is_reported(tmp_path, monkeypatch, capsys):
    path = tmp_path / "input.csv"
    path.write_text("0,1,1\n1,0,3\n1,3,0\n")
    monkeypatch.setattr(sys, "argv", ["proteingen-geometry", str(path)])
    main()
    report = json.loads(capsys.readouterr().out)
    assert report["triangle_violation_count"] > 0
    assert not report["euclidean_gram_valid"]


@pytest.mark.parametrize(
    "matrix, diagnostic",
    [
        ("0,1,1\n2,0,1\n1,1,0", "symmetry_error_max_angstrom"),
        ("0,-1\n-1,0", "negative_distance_count"),
    ],
)
def test_gram_check_does_not_override_input_defects(tmp_path, monkeypatch, capsys, matrix, diagnostic):
    path = tmp_path / "matrix.csv"
    path.write_text(matrix)
    monkeypatch.setattr(sys, "argv", ["proteingen-geometry", str(path)])
    main()
    report = json.loads(capsys.readouterr().out)
    assert report[diagnostic] == 1
    assert report["euclidean_gram_valid"] is True
