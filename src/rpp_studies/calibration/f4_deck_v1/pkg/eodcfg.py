"""Paths for the EOD rover-frame run (the same scripts in the cloud session and on the PC).
EOD_WORK   work folder: station json, scapes, joint data and results (default: this folder)
MPPP_HOME  the MPPP checkout (src/, studies/rover_frame)
NAVJOINT   the 3 Nov Navcam joint folder (M2020_N{L,R}_fisheye_tangential.json: the law)"""
import os
PKG = os.path.dirname(os.path.abspath(__file__))
WORK = os.environ.get('EOD_WORK', PKG)
MPPP_HOME = os.environ.get('MPPP_HOME', '/home/claude/MPPP')
NAVJOINT = os.environ.get('NAVJOINT', '/mnt/user-data/uploads/rover_blocks/camera_analysis/navcal_tied_20261103/navcam_joint')
def W(*a): return os.path.join(WORK, *a)
def K(*a): return os.path.join(PKG, *a)
def J(name): return os.path.join(NAVJOINT, name)
