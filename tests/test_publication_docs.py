"""Check links and provenance for the new public entry points."""

import hashlib
import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def test_public_entrypoint_relative_links_exist():
    for relative in (
        "README.md",
        "examples/README.md",
        "docs/research_progression.md",
        "docs/reproducibility.md",
        "docs/datasets_and_splits.md",
        "docs/architecture.md",
        "docs/limitations.md",
        "docs/handoff.md",
        "docs/results_and_evidence.md",
        "docs/publication/academic_validation.md",
    ):
        page = ROOT / relative
        for link in re.findall(r"\]\(([^)]+)\)", page.read_text()):
            if "://" in link or link.startswith("#"):
                continue
            assert (page.parent / link.split("#")[0]).exists(), (relative, link)


def test_original_result_reports_match_provenance_hashes():
    records = json.loads((ROOT / "docs/publication/integration_sources.json").read_text())
    assert len({r["path"] for r in records}) == len(records)
    for record in records:
        path = ROOT / record["path"]
        assert path.is_file()
        if "sha256" in record:
            assert hashlib.sha256(path.read_bytes()).hexdigest() == record["sha256"]
