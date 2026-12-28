# Tutorial: from the PDS to a 3D station

A notebook with one command per step takes you from an empty folder to one of Perseverance's stops, Van Zyl Overlook,
in 3D in your browser.

[Open the notebook on GitHub](https://github.com/ctate7163/RPP/blob/main/notebooks/van_zyl_tutorial.ipynb){ .md-button }

Download it, open it in Jupyter, and run the cells from top to bottom. The same steps in a terminal:

```bash
pip install "rover-photogrammetry[pipeline,stations]>=1.2.2"
rpp doctor
rpp pds fetch --sols 49 71 --cameras ncam fcam rcam --dest ~/rpp_van_zyl/pds
rpp run van_zyl_overlook --pds ~/rpp_van_zyl/pds --root ~/rpp_van_zyl/blocks
rpp single-sites Sol0052 --root ~/rpp_van_zyl/blocks --out ~/rpp_van_zyl/stations --publish ~/rpp_van_zyl/viewer
rpp view ~/rpp_van_zyl/viewer
```

In a Windows Anaconda Prompt, write `%USERPROFILE%` in place of `~`.

| step | what it makes | needs |
|---|---|---|
| `rpp doctor` | a list of what is installed and what is missing | |
| `rpp pds fetch` | the calibrated images of sols 49 to 71, with their labels | the internet |
| `rpp run` | the aligned block and its health report | a GPU helps |
| `rpp single-sites` | the terrain, the stereo panorama and the 3D models of the stop of sol 52 | an NVIDIA GPU ([setup](installation.md#the-gpu-for-station-products)) |
| `rpp view` | the viewer, in your browser | |

- **Time.** The first full run takes hours. For a smaller first try, download sol 52 alone (`--sols 52`) into another
  folder; the other commands stay the same.
- **If a step stops,** run the same command again. Files already downloaded and steps already finished are kept.
- **Without an NVIDIA GPU,** stop after `rpp run`: the aligned block opens in COLMAP, Metashape and Nerfstudio
  ([Downstream exports](exports.md)), and the finished station is in the
  [public viewer](https://ctate7163.github.io/rpv/).
- **Another place:** `rpp pds fetch` reaches sols up to about 650
  ([why, and what to do for later ones](quickstart.md#2-fetch-the-example-data)).

## In a notebook of your own

```python
%load_ext rover_photogrammetry.notebook
%rpp doctor
```

`%rpp` runs any `rpp` command in the notebook's own Python, shows its output as it comes, and stops "Run All" when the
command fails.
