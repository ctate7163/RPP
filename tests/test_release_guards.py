"""1.1.0: the release guards of 30 Nov 2026 made tests (docs/RELEASING.md, 'Rules for future versions')."""
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]


def test_torch_and_torchvision_load_together():
    """Rule 8: a torchvision built for another torch fails as 'operator torchvision::nms does not exist' in 15 mask
    tests; here it fails once, by name."""
    torch = pytest.importorskip("torch")
    tv = pytest.importorskip("torchvision")
    boxes = torch.tensor([[0.0, 0.0, 10.0, 10.0], [1.0, 1.0, 11.0, 11.0]])
    keep = tv.ops.nms(boxes, torch.tensor([0.9, 0.8]), 0.5)
    assert keep.tolist() == [0]


def test_release_workflow_publishes_the_github_release_and_checks_3p11():
    """Zenodo archives published GitHub releases, not tags; the build job parses the sources on 3.11 (rule 2)."""
    y = (ROOT / ".github" / "workflows" / "release.yml").read_text(encoding="utf-8")
    assert "github-release:" in y and "gh release create" in y and "needs: pypi" in y
    assert 'python-version: "3.11"' in y and "parses on 3.11" in y
    assert "import rover_photogrammetry" not in y.split("github-release:")[0].replace("import rover_photogrammetry.paths", "")   # rule 1: the build job never imports rpp


def test_readme_cites_the_concept_doi_only():
    for f in ("README.md", "docs/citing.md", "CITATION.cff"):
        t = (ROOT / f).read_text(encoding="utf-8")
        assert "10.5281/zenodo.24408629" in t and "24408630" not in t, f
