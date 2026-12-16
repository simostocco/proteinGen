"""Assess one finite, square CSV distance matrix in angstroms."""

import argparse
import json
from pathlib import Path

import numpy as np

from .distance_matrix_quality import assess_distance_matrix


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("matrix", type=Path)
    args = parser.parse_args()
    try:
        matrix = np.loadtxt(args.matrix, delimiter=",", ndmin=2)
        if matrix.size == 0 or not np.isfinite(matrix).all():
            raise ValueError("expected a nonempty finite matrix")
        with np.errstate(over="raise", invalid="raise"):
            report = assess_distance_matrix(matrix)
        print(json.dumps(report, allow_nan=False, indent=2))
    except (OSError, ValueError, FloatingPointError, np.linalg.LinAlgError) as exc:
        parser.error(str(exc))
