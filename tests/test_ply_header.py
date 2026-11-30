"""1.1.0: PLY headers ended by \\r\\n (COLMAP on Windows) - the reader that kept make_figures.bat on JOSS figure 3."""
import numpy as np
import pytest

from rpp.sfm.dense import read_ply_header, read_ply_vertices, PLY_HEADER_MAX_BYTES


def _ply(path, eol, n=1000):
    head = eol.join(["ply", "format binary_little_endian 1.0", f"element vertex {n}", "property float x",
                     "property float y", "property float z", "property uchar red", "property uchar green",
                     "property uchar blue", "end_header"]) + eol
    rec = np.zeros(n, dtype=[("x", "<f4"), ("y", "<f4"), ("z", "<f4"), ("red", "u1"), ("green", "u1"), ("blue", "u1")])
    rec["x"] = np.arange(n)
    rec["red"] = 7
    path.write_bytes(head.encode("ascii") + rec.tobytes())
    return rec


@pytest.mark.parametrize("eol", ["\n", "\r\n"])
def test_both_line_ends(tmp_path, eol):
    f = tmp_path / "fused.ply"
    rec = _ply(f, eol)
    head, data = read_ply_vertices(f)
    assert head.rstrip(b"\r\n").endswith(b"end_header")
    assert np.array_equal(data["x"], rec["x"])


def test_joss_read_cloud_reads_a_crlf_header(tmp_path):
    jf = pytest.importorskip("rpp_studies.paper.joss_figures")
    f = tmp_path / "fused.ply"
    _ply(f, "\r\n", 500)
    X, RGB = jf.read_cloud(f)
    assert len(X) == 500 and RGB[0, 0] == 7


def test_no_header_end_is_an_error_not_a_hang(tmp_path):
    f = tmp_path / "bad.ply"
    f.write_bytes(b"ply\r\nformat binary_little_endian 1.0\r\n" + bytes(range(256)) * (4 * PLY_HEADER_MAX_BYTES // 256))
    with open(f, "rb") as fh, pytest.raises(ValueError):
        read_ply_header(fh, f)
