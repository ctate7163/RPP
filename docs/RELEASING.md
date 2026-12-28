# Releasing RPP

How a version gets from a commit to PyPI. For the maintainers; a user needs none of this.

## Before the tag

1. **The version** stands in five places, and tests compare them: `__version__` in `src/rover_photogrammetry/__init__.py`, `version` and
   `date-released` in `CITATION.cff`, the line under the title of `README.md` and of `docs/index.md`, and a section `## X.Y.Z` in
   `CHANGELOG.md`. That section becomes the text of the GitHub release.
2. **What ships as a finished file is there:** the camera models in use (`rpp cmods ship` copies them into the package; `git status` shows a file that was
   never added), and the default mask model, which must be on Hugging Face. Its entry in `src/rover_photogrammetry/data/models.json` holds the
   address, the size and the SHA-256, and `rpp mask fetch --name NAME` with an empty `RPP_CACHE` gives what a new user gets. A released name
   always means the same bytes: a new model gets a new name.
3. **The changelog says what is made again.** A changed default can mean that every block is aligned again, and a change in code that a station
   step ran makes every station again (`tests/test_station_keys.py`).
4. **The tests pass** on a computer with a GPU, with the two PDS products (`RPP_TEST_FETCH=1`), and the tutorial runs from a new environment.
5. **Push to `main`.** The workflows `tests`, `docs` and `wheel` have to pass, and `wheel on macOS` when GitHub has a machine for it.

A rehearsal, when the packaging has changed: *Actions > release > Run workflow* uploads to TestPyPI only.

## The tag

```bash
git tag vX.Y.Z
git push origin vX.Y.Z
```

The workflow `release` then builds the wheel and the source archive, checks them (the version against the tag, no data in the wheel, a clean
install) and **waits for a maintainer's approval** before it uploads to PyPI (*Actions > release > the run > Review deployments*). After the
upload it publishes the GitHub release, and Zenodo archives that and gives the version its DOI. The DOI in `README.md`, `CITATION.cff` and
[Citing](citing.md) is the one that always leads to the newest version; it stays.

A version number can be uploaded to PyPI once. A mistake needs a new number.

Between the push to `main` and the approval, the documentation asks for a version that nobody can install yet, so keep that time short.

## How it is set up

- **PyPI** knows the repository and the workflow `release.yml` as a [trusted publisher](https://docs.pypi.org/trusted-publishers/) with the environment
  `pypi`, and TestPyPI the same with `testpypi`. No password or token is stored anywhere. The environment `pypi` on GitHub has a required reviewer.
- **The documentation** is built by the workflow `docs` and published with GitHub Pages (*Settings > Pages > Source: GitHub Actions*).
- **Zenodo** archives every published GitHub release (the repository is switched on in the Zenodo profile, under *GitHub*). It reads `CITATION.cff`.
- **JOSS** reviews the software and a paper together ([how to submit](https://joss.readthedocs.io/en/latest/submitting.html)). It wants the paper in the
  repository, a tagged release of the reviewed state, and that release's own DOI. Ours is on the branch `joss-paper`, which JOSS accepts: a push there
  checks it and builds the draft.
