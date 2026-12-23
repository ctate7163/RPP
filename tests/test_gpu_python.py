"""1.1.5: the GPU python runs the installed rpp with its own pycolmap (rpp.sfm.gpu._BOOT)."""
import sys
from pathlib import Path


def test_the_gpu_python_runs_this_rpp_with_its_own_pycolmap(tmp_path):
    """A pip-installed RPP sits in site-packages beside the main environment's pycolmap (no CUDA).  The GPU python
    was given that whole folder first on its path, so it imported that pycolmap and not its own."""
    import os
    import subprocess
    from rpp.sfm import gpu
    site = tmp_path / "site-packages"                    # the main environment: rpp and its CPU pycolmap
    (site / "rpp" / "sfm").mkdir(parents=True)
    (site / "rpp" / "__init__.py").write_text("")
    (site / "rpp" / "sfm" / "__init__.py").write_text("")
    (site / "rpp" / "sfm" / "gpu.py").write_text(
        "def _main(argv):\n    import pycolmap\n    print(pycolmap.__version__, pycolmap.has_cuda, __file__)\n")
    (site / "pycolmap").mkdir()
    (site / "pycolmap" / "__init__.py").write_text("__version__ = 'main'\nhas_cuda = False\n")
    own = tmp_path / "gpu_env"                           # the GPU environment's own pycolmap
    (own / "pycolmap").mkdir(parents=True)
    (own / "pycolmap" / "__init__.py").write_text("__version__ = 'own'\nhas_cuda = True\n")
    r = subprocess.run([sys.executable, "-c", gpu._BOOT, str(site), "check"], capture_output=True, text=True,
                       env=dict(os.environ, PYTHONPATH=str(own)), timeout=120)
    assert r.returncode == 0, r.stderr
    version, cuda, where = r.stdout.split(maxsplit=2)
    assert (version, cuda) == ("own", "True") and Path(where.strip()).parent.parent.parent == site
