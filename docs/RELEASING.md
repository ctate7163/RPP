# Releasing RPP

This covers four things:

1. the code, pushed to `https://github.com/ctate7163/RPP`;
2. the mask model on **Hugging Face** (sections 2 to 6);
3. the documentation site, the Zenodo DOI and the JOSS submission (section 7);
4. the package on **PyPI**, <https://pypi.org/project/rover-photogrammetry/> (section 8).

RPP downloads the model from the URLs in `src/rover_photogrammetry/data/models.json` and checks the SHA-256 against the value stored there. From 0.31.2 the default model (`rpp_mask_v5` since 1.0, `rpp_mask_v3` before) has one URL, on Hugging Face (`ctate7163/rpp-mask`), and a registry name always means that released file: a cached copy with another SHA-256 is downloaded again, and a local checkpoint stands in only with `RPP_MASK_LOCAL_FALLBACK=1`. Older models (v1, v2) keep their Hugging Face and GitHub-release URLs. The model is not stored in git, for two reasons: GitHub rejects files over 100 MB, and a large file in history makes every clone slower forever.

Commands are for Windows (Anaconda Prompt or PowerShell). On Linux and macOS the same commands work with `/` paths.

---

## Release 1.0.0: the checklist

1.0.0rc1 is the code of 1.0. These steps turn it into 1.0.0, in this order. Each step names the section below that
has the commands.

1. **Camera models.** After the third freeze run is reviewed and its models are promoted, copy the models in use
   into the package: `rpp cmods ship`, then check `rpp cmods list` and commit `src/rover_photogrammetry/data/cmods/`. Fill the
   freeze-3 numbers into `docs/status.md`.
2. **Mask model.** `rpp_mask_v5` is the default, and its registry entry has no SHA-256 yet. Export and upload it
   (section 6: `upload_mask_models.bat`), then commit the `models.json` that the upload wrote (`sha256`, `bytes`,
   `"released": true`). The test `test_a_final_release_has_its_default_mask_on_hugging_face` fails for a final
   version until this is done.
3. **Version.** Set `__version__ = "1.0.0"` in `src/rover_photogrammetry/__init__.py`, `RPV_VERSION` in
   `src/rover_photogrammetry/viewer/index.html`, `version` and `date-released` in `CITATION.cff`, the version line under the title of
   `README.md` and `docs/index.md` (a test compares it with `CITATION.cff`), and add `## 1.0.0` to
   `CHANGELOG.md`. Remove the release-candidate note in `docs/status.md`. Run `pytest -q` and
   `mkdocs build --strict`.
4. **GitHub.** Merge into `main` and push. Check that the `tests`, `docs` and `release` workflows pass (`wheel on macOS` too, when GitHub
   has a macOS machine for it) (Pages
   source: GitHub Actions, section 7).
5. **TestPyPI rehearsal.** *Actions > release > Run workflow* publishes to TestPyPI (section 8). Install it in a
   clean conda environment and run the quick start.
6. **The release.** Publish the GitHub release `v1.0.0` with the title `RPP 1.0.0`. The tag starts the PyPI
   upload; the release makes Zenodo archive it and mint the DOIs (section 7). A PyPI version number can never be
   uploaded again, so do this once.
7. **After the release.** Put the Zenodo concept DOI into `README.md` (badge), `CITATION.cff` and `docs/citing.md`.
   Upload the Hugging Face model card (section 4) and check the dataset card of `ctate7163/rpp-rpv`.

---

## 0. One-time setup

* **Git:** `git --version`. If it is missing, install [Git for Windows](https://git-scm.com/download/win) or run `conda install git`.
* **GitHub CLI** (optional, simplifies releases): `winget install GitHub.cli`, then `gh auth login`.
* **Hugging Face:** `pip install -U huggingface_hub`, then `huggingface-cli login` (or `hf auth login` in newer versions). Use a token with *write* access from https://huggingface.co/settings/tokens.
* On github.com, create an **empty** repository `ctate7163/rpp`: no README, no license, no .gitignore. The files come from the bundle.

## 1. Push the code (first time, from the bundle)

The release was prepared as a git bundle: one file holding the repository and its history, with the tags `v0.13.0` to `v0.21.1`.

```bat
cd /d D:\code
git clone D:\code\RPP\release_v0p21\rpp_v0p21.bundle RPP_git
cd RPP_git
git remote set-url origin https://github.com/ctate7163/RPP.git
git push -u origin main
git push origin --tags
```

`git log --oneline --decorate` should show fourteen commits, tagged `v0.21.1`, `v0.21.0`, `v0.20.1`, `v0.20.0`, `v0.15.0`, `v0.14.7`, `v0.14.6`, `v0.14.5`, `v0.14.4`, `v0.14.3`, `v0.14.2`, `v0.14.1`, `v0.14.0` and `v0.13.0`. The first push opens a browser window (or asks for a token) to sign in to GitHub.

Then work in `D:\code\RPP_git`:
* `pip install -e .[mask,sfm]` in your main environment.
* Your old `D:\code\RPP` stays as it was, with your checkpoints, runs and older notebooks.
* To keep training into the old checkpoints folder, set `RPP_CHECKPOINTS=D:\code\RPP\checkpoints`, e.g. with `setx RPP_CHECKPOINTS D:\code\RPP\checkpoints` and a new terminal.

Later releases: commit, `git tag vX.Y.Z`, `git push && git push --tags`.

## 2 to 6. The mask model

A mask model is released by the authors' training code (not in this repository): it writes the safetensors file, uploads
it with its card to `ctate7163/rpp-mask` on Hugging Face and checks the download. In this repository a release needs

1. the model's entry in `src/rover_photogrammetry/data/models.json`: file name, size, SHA-256, URL, `"released": true`;
2. `"default": "<name>"` there, if it is to be the default. A new default is another configuration: every block is
   processed and aligned again;
3. `rpp mask fetch --name <name>` with an empty `RPP_CACHE`: what a new user gets;
4. a line in `CHANGELOG.md`.

A released name always means the same bytes. A new model gets a new name, and the old URL keeps working.

## 7. Zenodo DOI and JOSS

JOSS needs a documentation page and an archived release with a DOI. The documentation site
(`mkdocs.yml`, `docs/`) is built and deployed by `.github/workflows/docs.yml`; the archive metadata is in
`CITATION.cff` (1.0: there is no `.zenodo.json`, which would override it completely on Zenodo). The steps below are done by hand on github.com and zenodo.org; they cannot be
automated from the repository.

### One-time setup

1. **Make the repository public.** GitHub: *Settings > General > Danger Zone > Change repository visibility*. JOSS
   requires a repository that can be cloned without registration and an issue tracker readable without
   registration [1].
2. **Enable GitHub Pages.** GitHub: *Settings > Pages > Build and deployment > Source: GitHub Actions*. The next push
   to `main` runs the `docs` workflow and publishes <https://ctate7163.github.io/RPP/>. Check the run under
   *Actions > docs*.
3. **Log in to Zenodo with GitHub.** Open <https://zenodo.org>, *Log in > Log in with GitHub*, and authorize the
   Zenodo application.
4. **Enable the repository in Zenodo.** In Zenodo, profile menu > *GitHub*, click *Sync now*, find
   `ctate7163/rpp` and switch it on. From then on every GitHub release is archived automatically [2].
5. **The ORCID** is in `CITATION.cff`. Validate the file with `pip install cffconvert` and
   `cffconvert --validate -i CITATION.cff` (in an environment of its own: cffconvert needs an old jsonschema).

### Release 0.92.0 and get the DOI

6. Check that `src/rover_photogrammetry/__init__.py` (`__version__`), `CITATION.cff` (`version`, `date-released`) and
   `CHANGELOG.md` all say 0.92.0. Commit and push to `main`.
7. **Create the GitHub release** with the tag `v0.92.0`:

   ```bat
   git tag v0.92.0
   git push origin v0.92.0
   gh release create v0.92.0 --repo ctate7163/rpp --title "RPP 0.92.0" --notes "See CHANGELOG.md"
   ```

   Or on the web: *Releases > Draft a new release*, tag `v0.92.0`, *Publish release*. Zenodo archives the release
   and mints two DOIs: a **version DOI** for 0.92.0 and a **concept DOI** that always resolves to the latest
   version. Processing can take some time [3]. Zenodo reads `CITATION.cff` when there is no `.zenodo.json` [4]; GitHub uses the same file for "Cite this
   repository".
8. On the Zenodo record, check the title, creator, license and keywords.
9. **Copy the concept DOI** (`10.5281/zenodo.NNNNNNN`) into:
   * `README.md`: replace `XXXXXXX` in the DOI badge (the badge snippet is also on the Zenodo record, under the DOI);
   * `CITATION.cff`: uncomment the `doi:` line and set the concept DOI;
   * `docs/citing.md`: replace `XXXXXXX`.

   Commit and push. These edits come after the tag, so they are in the next release, not in 0.92.0.

### JOSS submission

10. Submit at <https://joss.theoj.org/papers/new> with the repository URL `https://github.com/ctate7163/RPP`, the
    version (`0.92.0`) and the archive DOI from step 9. The paper (`paper/paper.md`, `paper/paper.bib`) must be in
    the same repository [1].
11. **At acceptance**, JOSS asks for a tagged release of the reviewed software and its archive DOI [1]. Make the
    release with any changes from the review (for example `v0.93.0` or `v1.0.0`, with `__version__`,
    `CITATION.cff` and `CHANGELOG.md` updated), let Zenodo archive it, and post that version's DOI (the version
    DOI, not the concept DOI) and the version number in the review issue.

References:

1. JOSS, *Submitting a paper to JOSS*: <https://joss.readthedocs.io/en/latest/submitting.html>
2. Zenodo, *Enable a repository*: <https://help.zenodo.org/docs/github/enable-repository/>
3. Zenodo, *Archive a release from GitHub*: <https://help.zenodo.org/docs/github/archive-software/github-upload/>
4. Zenodo, *Describe your software*: <https://help.zenodo.org/docs/github/describe-software/>

## 8. PyPI (`pip install rover-photogrammetry`)

The distribution is `rover-photogrammetry` (0.99.46, Christian, 19 Nov 2026: "I like rover-photogrammetry because it
is shorter and general to the pipeline and viewer"; `rover-photogrammetry-pipeline` from 0.99.0). The import package
and the command stay `rpp`; the PyPI package named `rpp` is another project (a REAPER file parser).

`.github/workflows/release.yml` builds the sdist and the wheel and checks them (`twine check --strict`, the version
against the tag, no checkpoints, PDS products or run folders in the wheel, a clean install of the wheel). Pushing a
tag `vX.Y.Z` uploads to PyPI; *Actions > release > Run workflow* uploads to TestPyPI only. It uses PyPI **trusted
publishing**: GitHub proves to PyPI which repository and workflow is uploading, so no API token is stored anywhere [5].

### Accounts (website logins only; no code holds them)

- PyPI: `ctate7163`
- TestPyPI: `ctate71`

### One-time setup (on pypi.org and github.com, by hand)

1. Two-factor authentication on both accounts (PyPI requires it to publish).
2. **Add a pending publisher** [6]: pypi.org, logged in as ctate7163, *Account > Publishing > Add a new pending
   publisher > GitHub*:
   * PyPI project name: `rover-photogrammetry`
   * Owner: `ctate7163`
   * Repository name: the repository's current name on GitHub
   * Workflow name: `release.yml`
   * Environment name: `pypi`

   On test.pypi.org, logged in as ctate71, the same with the environment name `testpypi`. A pending publisher does not
   reserve the name; only the first upload does.
3. GitHub: *Settings > Environments > New environment*: `pypi` (optionally with *Required reviewers* = you, so an
   upload waits for your click) and `testpypi`.

### Each release

4. Before the release, the camera models in use must be committed: models promoted on the PC
   (`src/rover_photogrammetry/data/cmods/`) are untracked files until they are added - `git status src/rover_photogrammetry/data/cmods`, then `git add`
   and commit them - otherwise the wheel ships without them.
5. Check the version in `src/rover_photogrammetry/__init__.py`, `CITATION.cff` and `CHANGELOG.md`, then build locally once:

   ```bat
   pip install build twine
   python -m build
   python -m twine check --strict dist\*
   ```

6. Rehearsal: *Actions > release > Run workflow*: it builds and uploads to TestPyPI only. Check
   `https://test.pypi.org/project/rover-photogrammetry/`, then in a clean conda environment
   `pip install -i https://test.pypi.org/simple/ --extra-index-url https://pypi.org/simple/ rover-photogrammetry`.
7. `git tag vX.Y.Z` and `git push origin vX.Y.Z`: the workflow uploads to PyPI; check
   <https://pypi.org/project/rover-photogrammetry/>. A version can be uploaded only once - a fix needs a new version
   number. The GitHub release for Zenodo (section 7) is made from the same tag.

### Manual fallback (twine)

With an API token from the PyPI account page (scoped to the project after the first upload):
`python -m twine upload dist\*` with the user name `__token__` and the token entered at the prompt, or kept in the
keyring, or in `%USERPROFILE%\.pypirc` on the maintainer's PC (`[pypi]`, `username = __token__`). The token is never
committed.

The wheel holds the package and its data (site definitions, camera models in use, lists, waypoint snapshot); the
sdist adds the tests. The notebooks, the paper and the documentation site stay in the repository
(`MANIFEST.in`).

5. PyPI, *Trusted publishers*: <https://docs.pypi.org/trusted-publishers/>
6. PyPI, *Creating a PyPI project with a trusted publisher*: <https://docs.pypi.org/trusted-publishers/creating-a-project-through-oidc/>
