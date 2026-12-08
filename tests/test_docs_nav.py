"""Every top-level page in docs/ is named in mkdocs.yml (nav, not_in_nav or exclude_docs).

The docs workflow builds with ``mkdocs build --strict``, where a page left out of the nav is a warning and so an error:
docs/3d-assets.md (z95) failed every push to main until z117 put it in the nav."""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def test_every_docs_page_is_in_mkdocs_yml():
    cfg = (ROOT / "mkdocs.yml").read_text(encoding="utf-8")
    missing = [p.name for p in sorted((ROOT / "docs").glob("*.md")) if p.name not in cfg]
    assert not missing, f"add these to the nav (or not_in_nav) in mkdocs.yml: {missing}"
