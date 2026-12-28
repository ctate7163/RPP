"""1.1.0: RPV visitor analytics - off without analytics.json, the file checked, the page's hooks in place."""
import json

import pytest

from rover_photogrammetry.ibr import web


def test_default_is_the_sites_umami_limited_to_its_domain(tmp_path, monkeypatch):
    """1.1.0 (1 Dec): the package's analytics.json - Umami for ctate7163.github.io only; RPP_ANALYTICS=none: none."""
    monkeypatch.delenv("RPP_ANALYTICS", raising=False)
    c = json.loads(web.install_analytics(tmp_path).read_text(encoding="utf-8"))
    assert c["website_id"] == "dea99fd8-791d-45d5-931e-5d65c189ab9d" and c["domains"] == "ctate7163.github.io"
    monkeypatch.setenv("RPP_ANALYTICS", "none")
    assert web.install_analytics(tmp_path) is None and not (tmp_path / "analytics.json").exists()


def test_config_is_checked_and_installed(tmp_path, monkeypatch):
    src = tmp_path / "a.json"
    src.write_text(json.dumps({"provider": "umami", "website_id": "abc-123"}), encoding="utf-8")
    site = tmp_path / "site"
    site.mkdir()
    monkeypatch.setenv("RPP_ANALYTICS", str(src))
    f = web.install_analytics(site)
    assert json.loads(f.read_text(encoding="utf-8"))["website_id"] == "abc-123"
    src.write_text(json.dumps({"provider": "umami"}), encoding="utf-8")
    with pytest.raises(ValueError):
        web.install_analytics(site)


def test_page_has_the_hooks():
    from rover_photogrammetry.viewer import page_dir
    html = (page_dir() / "index.html").read_text(encoding="utf-8")
    assert "analytics.open(p, mode)" in html and "fetch(new URL('analytics.json'" in html
    assert "globalPrivacyControl" in html and "doNotTrack" in html
    assert "SKY_WORDS_EL_DEG = 10" in html                  # 1.1.0 (1 Dec): 10 deg up (the words' center)
    assert "s.dataset.domains = cfg.domains" in html and "excludeSearch" in html
    assert "full3d: 'scape3d'" in html                       # links say full3d, and old scape3d links open
