"""1.1.0: RPV visitor analytics - off without analytics.json, the file checked, the page's hooks in place."""
import json

import pytest

from rpp.ibr import web


def test_no_config_means_no_analytics(tmp_path, monkeypatch):
    monkeypatch.delenv("RPP_ANALYTICS", raising=False)
    monkeypatch.delenv("MPPP_ANALYTICS", raising=False)
    assert web.install_analytics(tmp_path) is None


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
    from rpp.viewer import page_dir
    html = (page_dir() / "index.html").read_text(encoding="utf-8")
    assert "analytics.open(p, mode)" in html and "fetch(new URL('analytics.json'" in html
    assert "globalPrivacyControl" in html and "doNotTrack" in html
    assert "SKY_WORDS_EL_DEG = 4" in html
