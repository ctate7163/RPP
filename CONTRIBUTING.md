# Contributing to RPP

Thank you for your interest. RPP is developed by Christian Tate (Malin Space Science Systems) and released under
Apache-2.0.

**Questions and bug reports** go to the GitHub issue tracker. For a bug, include the RPP version
(`rpp version`), the command or function you called, the PDS product ids involved and the log
(`<WORK>/runs/<time>/log.txt`); a traceback is worth more than a description.

**Development setup**

```bash
conda create -n rpp -c conda-forge python=3.12 git -y
conda activate rpp
git clone --filter=blob:none https://github.com/ctate7163/RPP.git   # 60 MB with the whole history (1.4 GB without --filter)
cd RPP
pip install -e ".[all]"
pytest -q
python -m flake8 --select F src/rover_photogrammetry
```

The tests (`pytest -q`) take about half an hour on a laptop; `pytest -q tests/test_<module>.py`
runs one module. Set `RPP_TEST_FETCH=1` once so that the two PDS products some tests read are
downloaded from the PDS into the user cache (they are not in the repository; without them those tests are skipped).

**Pull requests**: one change per request, in one layer (core or station products: [how the code is
organized](https://ctate7163.github.io/RPP/architecture/)), with a test in the module's test file (`tests/test_<module>.py`) and a line in
`CHANGELOG.md` under that layer. Library code logs through `logging.getLogger("rpp.<module>")`, never `print`; no
machine-specific paths; no camera-model files outside `src/rover_photogrammetry/data/cmods/`. Research code that uses the package belongs
in a repository of its own. `tests/test_layers.py` holds the rule.

**Camera models and site definitions** are the author's decisions (`rpp cmods list`, `rpp sites list`); open an
issue before proposing a change to them.
