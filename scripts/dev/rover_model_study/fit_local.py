"""Run rpp.ibr.rover_fit.fit_station on a staged station (cloud session: poses from frames.bin/rigs.bin/project.json,
pictures from photometry_jpg).  usage: fit_local.py <staged station> <staged block colmap> <out dir>"""
import glob, json, os, shutil, sys
from pathlib import Path
import cv2
import pycolmap
HERE = Path(__file__).resolve()
sys.path.insert(0, str(HERE.parents[3] / "src")); sys.path.insert(0, str(HERE.parent))
from colmapbin import poses
from rpp.ibr import rover_fit as rf
from rpp.ibr import rover_model as rm
if os.environ.get('BASE_MODEL'):
    rm.ROVER_REFINED = False; rm._cache.clear()
S, B, OUT = Path(sys.argv[1]), sys.argv[2], Path(sys.argv[3])
OUT.mkdir(parents=True, exist_ok=True)
for f in ("rover_deck.json",):
    shutil.copy(S / "with_rover" / f, OUT / f)
shutil.copy(S / "station.json", OUT / "station.json")
for f in ("rover_deck_label.json", "rover_fit.json"):
    if (OUT / f).exists(): (OUT / f).unlink()
st = json.load(open(OUT / "station.json"))
names = rf.primary_frames(st)
ps = poses(B + "/sparse/cahv_ba", B + "/project.json")
frames = []
for n in names:
    jp = S / "photometry_jpg" / (n[:-4] + "_image.jpg")
    if n not in ps or not jp.is_file():
        continue
    mid, w, h, prm = ps[n]["cam"]
    cam = pycolmap.Camera(model="THIN_PRISM_FISHEYE", width=w, height=h, params=list(prm))
    frames.append(rf.Frame(n, ps[n]["R"], ps[n]["t"], cam, cv2.imread(str(jp), cv2.IMREAD_GRAYSCALE)))
import logging; logging.basicConfig(level=logging.INFO, format="%(message)s")
rec = rf.fit_station(None, OUT, frames=frames, samples=int(sys.argv[4]) if len(sys.argv) > 4 else rf.SAMPLES)
print(json.dumps({k: rec[k] for k in ("result", "points", "placement", "wheels", "vf_check", "frames_flagged", "seconds")}, indent=1, default=str))
