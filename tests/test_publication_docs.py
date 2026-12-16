"""Check local documentation and published file fingerprints offline."""

import hashlib
import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def test_relative_links_exist():
    pages = list(ROOT.glob("*.md"))
    for directory in ("docs", "scripts", "examples", "reports/experiments"):
        pages.extend((ROOT / directory).rglob("*.md"))
    for page in pages:
        for link in re.findall(r"\]\(([^)]+)\)", page.read_text(encoding="utf-8")):
            if "://" in link:
                continue
            path, _, anchor = link.partition("#")
            target = (page.parent / path).resolve() if path else page
            assert target.is_relative_to(ROOT) and target.exists(), (page, link)
            if anchor and target.suffix == ".md":
                headings = re.findall(r"^#+ (.+)$", target.read_text(encoding="utf-8"), re.MULTILINE)
                slugs = {re.sub(r"[^\w -]", "", h.lower()).replace(" ", "-") for h in headings}
                assert anchor in slugs, (page, link)


def test_release_files_match_provenance_hashes():
    records = json.loads((ROOT / "docs/publication/integration_sources.json").read_text())
    assert len({r["path"] for r in records}) == len(records)
    for record in records:
        path = ROOT / record["path"]
        assert path.is_file()
        if "sha256" in record:
            assert hashlib.sha256(path.read_bytes()).hexdigest() == record["sha256"]
