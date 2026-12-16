"""Evaluate the four historical E012 count models on labelled CSVs."""

import argparse
import csv
import json
import math
from pathlib import Path

from .e012 import baseline_ce, build_baselines, stratum
from .vocabulary import ProteinVocabulary, normalize_sequence


def read_sequences(path):
    vocab = ProteinVocabulary()
    sequences = {}
    with path.open(encoding="utf-8-sig", newline="") as stream:
        rows = csv.DictReader(stream, strict=True)
        if rows.fieldnames != ["id", "sequence"]:
            raise ValueError(f"{path}: expected CSV header id,sequence")
        for row in rows:
            identity = row["id"].strip()
            if None in row or not identity or identity in sequences:
                raise ValueError(f"{path}:{rows.line_num}: malformed row or empty/duplicate id")
            sequence = normalize_sequence(row["sequence"])
            vocab.validate_canonical(sequence)
            stratum(len(sequence))
            sequences[identity] = sequence
    if not sequences:
        raise ValueError(f"{path}: no sequences")
    return sequences


def aggregate(losses, lengths):
    """Mean of sequence CEs and mean over all target residues, in nats."""
    equal = math.fsum(losses) / len(losses)
    pooled = math.fsum(ce * n for ce, n in zip(losses, lengths, strict=True)) / sum(lengths)
    return {
        name: {"ce": ce, "perplexity": math.exp(ce)}
        for name, ce in (("equal_protein", equal), ("pooled_token", pooled))
    }


def evaluate(train_path, evaluation_path):
    train = read_sequences(train_path)
    held_out = read_sequences(evaluation_path)
    if train.keys() & held_out.keys() or set(train.values()) & set(held_out.values()):
        raise ValueError("TRAIN and evaluation overlap in ID or exact sequence")
    baseline = build_baselines([{"split": "train", "sequence": seq} for seq in train.values()])
    lengths = [len(seq) for seq in held_out.values()]
    scores = [baseline_ce(seq, baseline) for seq in held_out.values()]
    return {
        "train_records": len(train),
        "evaluation_records": len(held_out),
        "tokens": sum(lengths),
        "alpha": baseline["alpha"],
        "summary": {name: aggregate([row[name] for row in scores], lengths) for name in baseline["counts"]},
        "identities": [
            {
                "id": identity,
                "length": length,
                "metrics": {name: {"ce": ce, "perplexity": math.exp(ce)} for name, ce in row.items()},
            }
            for identity, length, row in zip(held_out, lengths, scores, strict=True)
        ],
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("train", type=Path)
    parser.add_argument("evaluation", type=Path)
    args = parser.parse_args()
    try:
        print(json.dumps(evaluate(args.train, args.evaluation), allow_nan=False, indent=2))
    except (OSError, ValueError, csv.Error) as exc:
        parser.error(str(exc))
