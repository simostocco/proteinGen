"""Reaggregate archived score columns only. No weights or sequences are used."""

import csv
import hashlib
import json
import math
from pathlib import Path
from statistics import fmean

ROOT = Path(__file__).resolve().parent


def reaggregate(root):
    records = json.loads((root / "sources.json").read_text())
    panels = {"primary_05000", "primary_10000", "independent_05000", "independent_10000"}
    if not isinstance(records, dict) or records.keys() != panels:
        raise ValueError("Expected the four primary and independent panels at 5,000 and 10,000 updates")
    output = {}
    for key, source in records.items():
        if not isinstance(source, dict) or "csv_sha256" not in source:
            raise ValueError(f"{key}: missing CSV checksum")
        path = root / (key + ".csv")
        if hashlib.sha256(path.read_bytes()).hexdigest() != source["csv_sha256"]:
            raise ValueError(f"{key}: score file checksum mismatch")
        with path.open(newline="") as stream:
            reader = csv.DictReader(stream, strict=True)
            if reader.fieldnames != ["length", "normal", "loss_sum", "bigram"]:
                raise ValueError(f"{key}: unexpected score columns")
            rows = list(reader)
        if len(rows) != 2048:
            raise ValueError(f"{key}: incomplete panel")
        equal = fmean(float(r["normal"]) for r in rows)
        pooled = math.fsum(float(r["loss_sum"]) for r in rows) / sum(int(r["length"]) for r in rows)
        output[key] = {
            "identities": len(rows),
            "equal_protein_ce": equal,
            "equal_protein_perplexity": math.exp(equal),
            "pooled_token_ce": pooled,
            "pooled_token_perplexity": math.exp(pooled),
            "equal_protein_ce_minus_bigram": fmean(float(r["normal"]) - float(r["bigram"]) for r in rows),
        }
    return output


if __name__ == "__main__":
    try:
        print(json.dumps(reaggregate(ROOT), indent=2, allow_nan=False))
    except (OSError, ValueError, KeyError, csv.Error) as error:
        raise SystemExit(f"Cannot read historical metrics: {error}") from error
