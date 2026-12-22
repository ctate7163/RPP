"""Joint A1: one bundle adjustment of all stations in the rover frame (RNAV), with one 3-D point per deck target.

Christian, 5 Nov: "align all of these in one sfm run so that they align the deck together. Add one more cold temp
360 station. The fiducal tie points should be one point for all images that see that fiducial."

Frame: RNAV.  Every station's frames, terrain points and deck observations are in it (joint_load.py, through each
station's deck pose).  The deck targets are seven 3-D points, each observed by every image at every station that
sees it, tied to the survey (0.05 mm per axis, TDF4 0.4 mm) - or, with --deck free, tied through one rigid transform
with a loose sigma (the deck's shape from the images, the survey only as the datum).

Parameters: frame poses (rig <- RNAV, 7, unit quaternion by a stiff penalty), terrain points, deck points, the Navcam
and Hazcam rigs (rotation and translation, 5 mm prior on the right centre as in A1).  Intrinsics are held at each
station's A1 values.  Options:
  --navrig station   one Navcam rig per station and temperature bin (A1's model)
  --navrig baseline  as station, but one baseline length shared by all (a stiff equality prior)
  --navrig shared    one Navcam rig (rotation and translation) for all stations
  --chain MODE       the pan-tilt chain inside the solve, per Navcam frame (resolver angles):
                       R_cam<-rnav = Q_e Ry(el)^T Rz(az)^T W,  C_e = P + Rz(az) (h + Ry(-el) c_e)
                     W, P (x, y), h, c_L, c_R shared by all stations; Q_L, Q_R shared or per station:
                     MODE = both (both shared), L (Q_L shared, Q_R per station: "only NR moves"),
                     R (Q_R shared, Q_L per station), none (both per station)

17 Nov 2026 (Christian, 16 Nov: "add the rear Hazcams the same way trace to the fiducal in the same way as the fhaz.
add Mastcam-Z frames and its deck pans to the deck joint, as a second, finer link"):
  --rhaz-shared      one body-fixed rear Hazcam mount (RL <- RNAV) and RL -> RR rig for all stations, as --fhaz-shared
  --zlink            the Mastcam-Z deck-pan stations (tag Z<ST>: the zdeck step's blocks, deck targets found in the Z
                     frames) in the joint: each ZL/ZR exposure one frame (ZR on a ZL -> ZR rig, one per zoom with
                     --zrig zoom), the ZL frames on the mast chain with a Z mount per zoom,
                       R_ZL<-rnav = Q_Z Ry(el)^T Rz(az)^T W,  C_ZL = P + G Rz(az) (h + Ry(-el) c_Z)
                     (W, P, h, G and the angle scales those of the Navcam chain).  Without it the Z stations are left out.
  --hold JR          the mast chain, Hazcam mounts, deck points and VF points held at a joint result's values (the
                     archive frames left out): a station on the solved deck joint, e.g. the Z34 pointing and baseline
                     of one deck pan from the fiducials and VFs alone (--only, --no-zdeck, --no-zvf)

17 Nov 2026, 07:08 (Christian: "The ncam rig likely has a yaw and roll temp component. Let's remove the pp temp dependence
and instead fit the roll pitch and yaw change with sol and temperature. Make this change for both the freeze3 and deck
joint runs"):
  --nav-pp-T off     the rig_T Navcam form: every Navcam camera's principal-point temperature terms taken out - a station
                     camera's own (the slopes its block applied, joint_load 17 Nov; older joint data: MPPP_CMODS's, else
                     NAVJOINT's), an archive frame's NAVJOINT's (the law it is made with): cx, cy then sit at their T0
                     values, the free station rigs (one per station and temperature bin) carry the stereo temperature
                     change as a rotation and the chain's qT the common pointing.  all_report.py fits pitch, yaw and roll
                     of the station rigs against sol and temperature (the candidate rig law).  The package runs every
                     joint this way (eod_pc NAV_FORMS, EOD_NAV_FORM=pp_T for the old form).

1 Dec 2026 (Christian: "the joints should be separate ... run them in a circular manor where the deck joint results feed
the block joints and vice versa"; the post-freeze-3 chain, rpp_studies.calibration.pf3):
  --nav-law DIR      every station Navcam camera (NL, NR) taken from the law in DIR (M2020_N{L,R}_fisheye_tangential.json)
                     at the median camera temperature and sol of its images, as the archive frames are (set NAVJOINT=DIR
                     too, so their law and the --nav-pp-T slopes are the same law's) - the deck joint on the block
                     joint's latest Navcam law without aligning the stations again.  The law is evaluated with RPP's
                     camera_at (--rpp-src, the RPP checkout's src folder: the 1.x forms), for the archive frames too.

18 Dec 2026 (Christian, freeze 4: "Build the free principal points into the deck joint"; the 8 Dec list: "one adjustment
for rig rotation, principal points and baseline").  This file is joint_ba.py of 1 Dec with one option more; joint_ba.py
is unchanged:
  --nav-pp free|R    the Navcam principal points as parameters of the joint: one offset (dcx, dcy; full-resolution px,
                     5120 x 3840) per eye, the same at every station and in every archive frame, added to the cameras'
                     principal points as the run made them (the law's, with --nav-pp-T off at its T0 value).  free: both
                     eyes; R: NR's alone (NL's is the gauge).  Each Navcam camera's cx, cy are freed and tied to its eye's
                     offset (times the camera's scale, width / 5120) at --nav-pp-tie-px (1e-3 px): the cameras' other
                     parameters stay held.  --nav-pp-sigma-px (5 px; 0: none) is a prior on each offset.  The result's
                     "nav_pp" has the offsets, the count of cameras tied and the largest tie residual; with --nav-pp-cov
                     also their formal sd and correlation (computed after the result is written: it needs much memory on
                     a large joint - the station jackknife is the error to use).
"""
# 18 Dec 2026 (freeze 4, "update the D1 tests to use high quality VFs ... the distant VFs might have the most error but
# are also the most valuable ones"): joint_ba_pp.py with --vf-sigma FILE (each VF's own observation sigma in full-res
# px, station and archive frames) and --vf-stats (per-VF residuals, coverage and position covariance after the solve:
# "vf_stats" in the result).  Made by make_joint_ba_vf.py.
import os as _os, sys as _sys; _sys.path.insert(0, _os.path.dirname(_os.path.abspath(__file__)))
import eodcfg as _EC
import argparse, json, os, pickle, sys, time
import numpy as np
from scipy.spatial.transform import Rotation as Rot
import pyceres
import pycolmap
import pycolmap.cost_functions as cf
sys.path.insert(0, os.path.join(_EC.MPPP_HOME, 'src'))
from mppp.calib import fiducials as F
from mppp.sfm.deck import TARGETS, survey_tie_class

MD = 1e3 * 180 / np.pi
SIG_TIE_PX, SIG_DECK_PX = 0.5, 0.35          # native px (as the blocks)
RIG_T_SIGMA = 0.005
SURVEY_MM, TDF4_MM = 0.05, 0.4
B0 = 424.01


def Rz(a): c, s = np.cos(a), np.sin(a); return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])
def Ry(a): c, s = np.cos(a), np.sin(a); return np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]])


def num_jac(f, params, sizes, r0, h=1e-7, which=None):
    J = []
    for b, (p, n) in enumerate(zip(params, sizes)):
        if which is not None and not which[b]:
            J.append(None); continue
        Jb = np.zeros((len(r0), n))
        for i in range(n):
            pp = [q.copy() for q in params]
            pp[b][i] += h
            Jb[:, i] = (f(pp) - r0) / h
        J.append(Jb)
    return J


class PyCost(pyceres.CostFunction):
    """A cost from a numpy function of the parameter blocks (numeric Jacobian)."""
    def __init__(self, fun, sizes, nres):
        super().__init__()
        self.fun, self.sizes = fun, list(sizes)
        self.set_num_residuals(nres)
        self.set_parameter_block_sizes(self.sizes)

    def Evaluate(self, parameters, residuals, jacobians):
        ps = [np.array(p, float) for p in parameters]
        r0 = self.fun(ps)
        residuals[:] = r0
        if jacobians is not None:
            Js = num_jac(self.fun, ps, self.sizes, r0, which=[j is not None for j in jacobians])
            for j, Jb in zip(jacobians, Js):
                if j is not None:
                    j[:] = Jb.ravel()
        return True


KEEP = []
VFSIG = {}                       # --vf-sigma: VF name -> observation sigma (full-res px)


def vf_cov(name, scale, default_native=0.5):
    """A VF observation's 2 x 2 covariance (full-res px^2): its own sigma, else the fixed 0.5 native px."""
    sg = VFSIG.get(name)
    sg = (default_native / scale) if sg is None else float(sg)
    return np.eye(2) * sg ** 2
NAVPP = {'L': np.zeros(2, dtype=np.float64), 'R': np.zeros(2, dtype=np.float64)}    # the principal-point offsets (full-res px)
NAVPPCTX = {'mode': 'off', 'tie': 1e-3, 'sigma': 5.0, 'ties': [], 'used': set()}


class PPTie(pyceres.CostFunction):
    """(c[2:4] - c0[2:4] - k d) / sigma on [a camera's parameters (n), its eye's offset d (2)]."""
    def __init__(self, c0, k, sigma):
        super().__init__()
        self.c0, self.k, self.sig, self.n = np.array(c0, float), float(k), float(sigma), len(c0)
        self.set_num_residuals(2)
        self.set_parameter_block_sizes([self.n, 2])

    def res(self, c, d):
        return np.array([c[2] - self.c0[2] - self.k * d[0], c[3] - self.c0[3] - self.k * d[1]]) / self.sig

    def Evaluate(self, parameters, residuals, jacobians):
        residuals[:] = self.res(np.asarray(parameters[0], float), np.asarray(parameters[1], float))
        if jacobians is not None:
            if jacobians[0] is not None:
                J = np.zeros((2, self.n)); J[0, 2] = J[1, 3] = 1.0 / self.sig
                jacobians[0][:] = J.ravel()
            if jacobians[1] is not None:
                jacobians[1][:] = (-self.k / self.sig * np.eye(2)).ravel()
        return True


class PPPrior(pyceres.CostFunction):
    """d / sigma on an eye's offset."""
    def __init__(self, sigma):
        super().__init__()
        self.sig = float(sigma)
        self.set_num_residuals(2)
        self.set_parameter_block_sizes([2])

    def Evaluate(self, parameters, residuals, jacobians):
        residuals[:] = np.asarray(parameters[0], float) / self.sig
        if jacobians is not None and jacobians[0] is not None:
            jacobians[0][:] = (np.eye(2) / self.sig).ravel()
        return True


def nav_pp_free(prob, c, eye, k, fxfy=False):
    """Free a Navcam camera's cx, cy (and fx, fy with ``fxfy``) and tie them to its eye's offset."""
    if not prob.has_parameter_block(c):
        return
    try:
        prob.set_parameter_block_variable(c)
    except Exception:                               # noqa: BLE001 - it was variable already
        pass
    free = ([0, 1] if fxfy else []) + [2, 3]
    prob.set_manifold(c, pyceres.SubsetManifold(len(c), [i for i in range(len(c)) if i not in free]))
    t_ = keep(PPTie(c.copy(), k, NAVPPCTX['tie'] * max(k, 1e-6)))
    prob.add_residual_block(t_, None, [c, NAVPP[eye]])
    NAVPPCTX['ties'].append((t_, c, eye))
    NAVPPCTX['used'].add(eye)


def keep(x):
    KEEP.append(x)
    return x


class UnitQ(pyceres.CostFunction):
    def __init__(self, eps=1e-6):
        super().__init__()
        self.eps = eps
        self.set_num_residuals(1)
        self.set_parameter_block_sizes([7])

    def Evaluate(self, parameters, residuals, jacobians):
        q = np.array(parameters[0][:4], float)
        residuals[0] = (q @ q - 1.0) / self.eps
        if jacobians is not None and jacobians[0] is not None:
            J = np.zeros(7); J[:4] = 2 * q / self.eps
            jacobians[0][:] = J
        return True


def qR(p):
    q = np.asarray(p[:4], float)
    return Rot.from_quat(q / np.linalg.norm(q)).as_matrix()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--navrig', default='station', choices=('station', 'baseline', 'shared'))
    ap.add_argument('--chain', default='off', choices=('off', 'both', 'L', 'R', 'none'))
    ap.add_argument('--deck', default='survey', choices=('survey', 'free'))
    ap.add_argument('--deck-free-mm', type=float, default=1.0)
    ap.add_argument('--chain-rot-mdeg', type=float, default=5.0)
    ap.add_argument('--chain-pos-mm', type=float, default=0.3)
    ap.add_argument('--exclude', default='')
    ap.add_argument('--deckfeat', default='', help='deck features (deckfeat.pkl): one shared 3-D point each, across stations')
    ap.add_argument('--deckfeat-drop', default='', help='json list of feature indices to leave out')
    ap.add_argument('--rigrot', default='pitch', choices=('pitch', 'full'),
                    help="Navcam rig rotation: pitch only (A1: yaw and roll held at the law), or all three")
    ap.add_argument('--iters', type=int, default=60)
    ap.add_argument('--vf', default='', help='vf_selected.json: vicarious fiducials, free shared points; adds the archive frames (vic.jsonl)')
    ap.add_argument('--vf-group-out', type=int, default=-1, help='jackknife: leave out archive frames with site %% 5 == k')
    ap.add_argument('--free-sep', action='store_true', help='free the lateral eye separation c_R,y - c_L,y in the chain')
    ap.add_argument('--st-group-out', type=int, default=-1, help='station jackknife group to leave out (index % 5)')
    ap.add_argument('--chain-exclude', default='', help='stations left out of the mast-chain terms (comma list)')
    ap.add_argument('--vf-station', default='', help='vfst.jsonl: VF marks measured in the station Navcam frames (vf_station.py)')
    ap.add_argument('--fhaz-shared', action='store_true', help='one body-fixed front Hazcam mount (and rig) for all stations')
    # 17 Nov 2026 (Christian, 16 Nov: "add the rear Hazcams the same way trace to the fiducal in the same way as the fhaz")
    ap.add_argument('--rhaz-shared', action='store_true', help='one body-fixed rear Hazcam mount (and rig) for all stations')
    ap.add_argument('--free-fxfy', action='store_true', help='Navcam fx and fy free per station camera (aspect test)')
    ap.add_argument('--free-targets', default='', help='surveyed targets left out of the survey tie (comma list): solved like a VF')
    ap.add_argument('--tdf4-free', action='store_true', help='TDF4 not tied to the survey (a vicarious fiducial)')
    ap.add_argument('--clusters', default='', help='rigid target clusters, e.g. "TDF1,TDF2,TDF3;AFT1,RPFA1,RPFA2": each tied to the survey '
                    'through its own free rigid transform (shape held, pose free); the rover frame is their mean (gauge)')
    ap.add_argument('--cluster-scale', action='store_true', help='each cluster also gets a free scale (the survey then sets no scale)')
    ap.add_argument('--bar', default='', help='bar.jsonl (bar_scale.py): LDIFF and RDIFF as two free points per archive pair, 909.90 mm apart')
    ap.add_argument('--bar-sigma-mm', type=float, default=0.1)
    ap.add_argument('--free-fxfy-haz', action='store_true', help='Hazcam fx and fy free per station camera (front; 17 Nov: and rear)')
    ap.add_argument('--chain-pos-tilt', action='store_true', help='free a rotation in the chain position model (azimuth-axis tilt and az zero)')
    ap.add_argument('--survey-sigma-mm', default='', help='per-axis survey sigma (RNAV x,y,z), e.g. 0.15,0.15,0.3 (default 0.05 each)')
    ap.add_argument('--target-sigma-scale', default='', help='per-target factor on the survey sigma, e.g. AFT1=2')
    ap.add_argument('--chain-angle-scale', default='off', choices=('off', 'el', 'both'),
                    help='free a scale on the resolver angles in the chain: el (elevation only) or both (az and el)')
    ap.add_argument('--chain-qT', action='store_true', help='free a camera-frame pointing rate per eye (mdeg/C) in the chain')
    ap.add_argument('--chain-angles', default='resolver', choices=('resolver', 'encoder'),
                    help='the RSM angles the chain uses (deck_joint: encoder); frames without encoder values are left out of the chain')
    ap.add_argument('--label-index', default='/mnt/user-data/uploads/rover_blocks/camera_analysis/rover_frame_labels.json',
                    help='product stem -> rsm angles (rover_frame_labels.json), with the station json frames as a second source')
    ap.add_argument('--nav-f-T-ppm', type=float, default=0.0, help="test: add this to the law's Navcam fx and fy temperature slope (ppm/C, about -20 C)")
    ap.add_argument('--nav-fy-ppm', type=float, default=0.0, help='test: scale every Navcam fy (station and archive) by this many ppm')
    ap.add_argument('--nav-cx-T-common', action='store_true',
                    help="17 Nov test: each Navcam eye's cx temperature slope replaced by the two eyes' mean (the law's stereo "
                         "part, NL +0.020 / NR -0.035 px/C, taken out of the cameras), so that the free station rigs carry it "
                         "as a rig yaw: is the pp motion with temperature a rig rotation?")
    ap.add_argument('--nav-pp-T', default='law', choices=('law', 'off'),
                    help="17 Nov (Christian: \"remove the pp temp dependence and instead fit the roll pitch and yaw change with sol "
                         "and temperature\"): off - the law's principal-point temperature terms (cx, cy of both eyes) taken out of "
                         "every Navcam camera (station and archive), so the free station rigs carry the stereo part as a rotation "
                         "and the chain's qT the common part; law - the cameras as the blocks made them")
    ap.add_argument('--zlink', action='store_true',
                    help='17 Nov: the Mastcam-Z deck-pan stations (tag Z...) in the joint - Z frames on the mast chain, a Z rig per zoom')
    ap.add_argument('--zrig', default='zoom', choices=('zoom', 'pair'),
                    help='--zlink: one ZL -> ZR rig per zoom for every pair (zoom), or one per pair (pair: the spread of the pair baselines)')
    ap.add_argument('--zchain-rot-mdeg', type=float, default=None, help='--zlink: the Z frames about the chain (default --chain-rot-mdeg)')
    ap.add_argument('--zchain-pos-mm', type=float, default=None, help='--zlink: the Z frame centers about the chain (default --chain-pos-mm)')
    ap.add_argument('--no-zdeck', action='store_true', help='--zlink test: the deck targets found in the Z frames left out')
    ap.add_argument('--no-zvf', action='store_true', help='--zlink test: the VF marks in the Z frames left out')
    ap.add_argument('--hold', default='', help='17 Nov: a joint result (jr_*.json) whose mast chain, Hazcam mounts, deck points and VF '
                                               'points are held (the archive frames left out)')
    ap.add_argument('--only', default='', help='17 Nov: only these stations (comma list)')
    ap.add_argument('--nav-law', default='', help='1 Dec 2026: the Navcam law (folder) every station Navcam camera is taken from (see the head)')
    ap.add_argument('--rpp-src', default='', help="1 Dec 2026, --nav-law: the RPP checkout's src folder (its camera_at evaluates the law)")
    ap.add_argument('--nav-pp', default='off', choices=('off', 'free', 'R'),
                    help='18 Dec 2026: the Navcam principal-point offsets as parameters (one per eye for all stations and '
                         'archive frames; R: the right eye alone) - see the head')
    ap.add_argument('--nav-pp-sigma-px', type=float, default=5.0, help='--nav-pp: the prior on each offset (full-res px; 0: none)')
    ap.add_argument('--nav-pp-tie-px', type=float, default=1e-3, help="--nav-pp: how tightly a camera's cx, cy follow the offset (full-res px)")
    ap.add_argument('--nav-pp-cov', action='store_true', help="--nav-pp: the offsets' formal covariance from Ceres, after the result is "
                    "written (it needs the whole problem's factorization: much memory on a large joint; the station jackknife gives the sd)")
    ap.add_argument('--vf-sigma', default='', help="18 Dec 2026: {VF name: sigma (full-res px)} - each VF's own observation sigma")
    ap.add_argument('--vf-stats', action='store_true', help='18 Dec 2026: per-VF residuals, coverage and position covariance in the result')
    ap.add_argument('--out', default='joint_out.json')
    ap.add_argument('--data', default=_EC.W('joint_data.pkl'))
    a = ap.parse_args()
    if a.nav_law:
        nav_law_setup(a)
    S = [s for s in pickle.load(open(a.data, 'rb')) if s['tag'] not in set(filter(None, a.exclude.split(',')))]
    tags_ = {s_['tag'] for s_ in S}
    if getattr(a, 'zlink', False):               # 17 Nov: a station's own 360 is in its Z deck-pan block too
        S = [s_ for s_ in S if ('Z' + s_['tag']) not in tags_]
    else:
        S = [s_ for s_ in S if not s_['tag'].startswith('Z')]
    if getattr(a, 'only', ''):
        S = [s_ for s_ in S if s_['tag'] in set(a.only.split(','))]
    if getattr(a, 'no_zdeck', False):
        for s_ in S:
            s_['deck'] = [o for o in s_['deck'] if not str(s_['cams'][s_['images'][o['image']]['camera']]['key']).startswith('Z')]
    HOLD.clear()
    if getattr(a, 'hold', ''):
        HOLD.update(json.load(open(a.hold)))
        print(f"held at {a.hold}: the mast chain, Hazcam mounts, deck and VF points", flush=True)
    ZPAIRS.clear(); ZCH.clear(); ZRIG.clear(); ZCHAIN_FUNS.clear()
    if getattr(a, 'zlink', False):
        print(f"Mastcam-Z: {pair_zcam(S)} stereo pairs as rig frames", flush=True)
    if a.st_group_out >= 0:                       # station jackknife: leave out the stations with index % 5 == k
        S = [s for i, s in enumerate(S) if i % 5 != a.st_group_out]
        print('station jackknife group', a.st_group_out, '->', [s['tag'] for s in S], flush=True)
    S_by_tag.update({s_['tag']: s_ for s_ in S})
    if a.chain_angles == 'encoder':
        load_encoder(a, S)
    prob = pyceres.Problem()
    OBS.clear(); OBS.update(tie=[], deck=[], ctx=None)
    KS[:] = 0.0; QT['L'][:] = 0.0; QT['R'][:] = 0.0
    PPT_APPLIED.clear(); PPT_SOURCES.clear()
    NAVPP['L'][:] = 0.0; NAVPP['R'][:] = 0.0
    VFSIG.clear()
    if a.vf_sigma:
        VFSIG.update({str(k): float(v) for k, v in json.load(open(a.vf_sigma)).items()})
        print(f"--vf-sigma: own observation sigma for {len(VFSIG)} VFs "
              f"({min(VFSIG.values()):.2f}-{max(VFSIG.values()):.2f} full-res px)", flush=True)
    NAVPPCTX.update(mode=a.nav_pp, tie=float(a.nav_pp_tie_px), sigma=float(a.nav_pp_sigma_px), ties=[], used=set())
    if getattr(a, 'nav_pp_T', 'law') == 'off':
        pp_T_law()                                    # 17 Nov: the rig_T form (prints the slopes taken out)
    FEAT_OF.clear(); FEAT_X.clear(); FEAT_OBS.clear()
    if a.deckfeat:
        feats = pickle.load(open(a.deckfeat, 'rb'))
        drop = set(json.load(open(a.deckfeat_drop))) if a.deckfeat_drop else set()
        for i, f in enumerate(feats):
            if i in drop:
                continue
            FEAT_X[i] = np.ascontiguousarray(f['X'], dtype=np.float64)
            FEAT_OBS[i] = []
            for t, pid in f['members']:
                FEAT_OF[(t, pid)] = i
        print(f"deck features: {len(FEAT_X)} shared points", flush=True)
    tie_loss, deck_loss = pyceres.CauchyLoss(2.0), pyceres.HuberLoss(3.0)
    P = F.survey_nav_m(list(TARGETS))
    groups = {'tie': [], 'deck': [], 'survey': [], 'chain_rot': [], 'chain_pos': [], 'rigprior': []}
    gstation = {}
    # ---- cameras (held), poses, rigs
    cam, pose, rigblk, rigkey = {}, {}, {}, {}
    POSES['pose'], POSES['rig'] = None, None
    nav_keys = []
    shared_nav = None
    for s in S:
        t = s['tag']
        for cid, c in s['cams'].items():
            cam[(t, cid)] = np.ascontiguousarray(c['params'], dtype=np.float64)
            law_set = False
            if a.nav_law and str(c['key'])[:2] in ('NL', 'NR'):          # 1 Dec 2026: the station camera from the law
                Tc = [im['T'] for im in s['images'].values() if im['camera'] == cid and im.get('T') is not None]
                Sc = [im['sol'] for im in s['images'].values() if im['camera'] == cid and im.get('sol') is not None]
                if Tc:
                    p_ = nav_law_camera(str(c['key'])[1], float(np.median(Tc)), float(np.median(Sc)) if Sc else None, c, t)
                    if p_ is not None:
                        cam[(t, cid)] = p_
                        law_set = True
            if a.nav_fy_ppm and str(c['key']).startswith('N'):         # test: the Navcam fy scaled (the k_el / fy link)
                cam[(t, cid)][1] *= 1 + a.nav_fy_ppm * 1e-6
            if a.nav_f_T_ppm and str(c['key']).startswith('N'):        # test: a change of the law's focal slope (ppm/C from -20 C)
                Tc = [im['T'] for im in s['images'].values() if im['camera'] == cid and im.get('T') is not None]
                if Tc:
                    cam[(t, cid)][:2] *= 1 + a.nav_f_T_ppm * 1e-6 * (float(np.median(Tc)) + 20.0)
            if getattr(a, 'nav_cx_T_common', False) and str(c['key'])[:2] in ('NL', 'NR'):    # 17 Nov test
                Tc = [im['T'] for im in s['images'].values() if im['camera'] == cid and im.get('T') is not None]
                if Tc:
                    cam[(t, cid)][2] += cx_common_shift(str(c['key'])[1], float(np.median(Tc)))
            if getattr(a, 'nav_pp_T', 'law') == 'off' and str(c['key'])[:2] in ('NL', 'NR'):   # 17 Nov: the rig_T form
                Tc = [im['T'] for im in s['images'].values() if im['camera'] == cid and im.get('T') is not None]
                if Tc:
                    # 1 Dec: a camera taken from --nav-law carries that law's pp(T), taken out as the archive frames' is
                    d_ = (pp_T_shift(str(c['key'])[1], float(np.median(Tc)), station=False) if law_set
                          else pp_T_shift(str(c['key'])[1], float(np.median(Tc)), s.get('nav_thermal')))
                    cam[(t, cid)][2] += d_[0]; cam[(t, cid)][3] += d_[1]
                    PPT_APPLIED.append((t, str(c['key']), float(np.median(Tc)), d_[0], d_[1]))
        for fid, f in s['frames'].items():
            pose[(t, fid)] = np.ascontiguousarray(f['pose'], dtype=np.float64)
        for rid, r in s['rigs'].items():
            for cid, arr in r['sensors'].items():
                key = s['cams'][cid]['key']
                is_nav = str(key).startswith('N')
                if is_nav and a.navrig == 'shared':
                    if shared_nav is None:
                        shared_nav = np.ascontiguousarray(arr, dtype=np.float64)
                    rigblk[(t, rid, cid)] = shared_nav
                else:
                    rigblk[(t, rid, cid)] = np.ascontiguousarray(arr, dtype=np.float64)
                rigkey[(t, rid, cid)] = key
                if is_nav:
                    nav_keys.append((t, rid, cid))
    def share_mount(ref_prefix, sensor_prefix):
        """One body-fixed Hazcam mount for all stations: every frame whose rig reference is a ref_prefix camera takes
        one pose (cam <- RNAV), every sensor_prefix rig sensor one rig.  A frame without the reference eye keeps a pose
        of its own."""
        shp_, shr_ = None, None
        for s_ in S:
            t_ = s_['tag']
            for fid, f in s_['frames'].items():
                ref = s_['rigs'][f['rig']]['ref']
                if str(s_['cams'][ref]['key']).startswith(ref_prefix):
                    if shp_ is None:
                        shp_ = pose[(t_, fid)]
                    pose[(t_, fid)] = shp_
            for (tt, rid, cid), arr in list(rigblk.items()):
                if tt == t_ and str(rigkey[(tt, rid, cid)]).startswith(sensor_prefix):
                    if shr_ is None:
                        shr_ = arr
                    rigblk[(tt, rid, cid)] = shr_
        return shp_, shr_
    shp = shr = rhp = rhr = None
    if a.fhaz_shared:
        shp, shr = share_mount('FL', 'F')
        print('front Hazcams: one mount for all stations', flush=True)
    if getattr(a, 'rhaz_shared', False):
        rhp, rhr = share_mount('RL', 'RR')
        print('rear Hazcams: ' + ('one mount for all stations' if rhp is not None else 'none in the data'), flush=True)
    if HOLD:                                      # the Hazcam mounts of the held joint, held
        for arr_p, arr_r, mk in ((shp, shr, 'fhaz_mount'), (rhp, rhr, 'rhaz_mount')):
            if arr_p is not None and HOLD.get(mk):
                arr_p[:] = HOLD[mk]['pose']; HELD.append(arr_p)
                if arr_r is not None and HOLD[mk].get('rig') is not None:
                    arr_r[:] = HOLD[mk]['rig']; HELD.append(arr_r)
    if getattr(a, 'zlink', False):
        share_zrig(rigblk, rigkey, a.zrig)
    # ---- terrain observations
    for s in S:
        t = s['tag']
        gstation.setdefault(t, {'tie': [], 'deck': []})
        per_img = {}
        im_scale = {iid: im['scale'] for iid, im in s['images'].items()}
        for iid, im in s['images'].items():
            fr = s['frames'][im['frame']]
            rig = s['rigs'][fr['rig']]
            c = s['cams'][im['camera']]
            cov = np.eye(2) * (SIG_TIE_PX / im['scale']) ** 2
            if im['camera'] == rig['ref']:
                per_img[iid] = (c['model'], cov, [pose[(t, im['frame'])], cam[(t, im['camera'])]], False)
            else:
                per_img[iid] = (c['model'], cov, [rigblk[(t, fr['rig'], im['camera'])], pose[(t, im['frame'])], cam[(t, im['camera'])]], True)
        for p in s['points']:
            fi = FEAT_OF.get((t, p.get('pid')))
            if fi is not None:
                X = FEAT_X[fi]                      # the shared deck feature
                FEAT_OBS[fi].extend((t, iid) for iid, _ in p['obs'])
            else:
                X = np.ascontiguousarray(p['X'], dtype=np.float64)
            p['arr'] = X
            for iid, uv in p['obs']:
                model, cov, blocks, rigged = per_img[iid]
                OBS['tie'].append((t, iid, X, uv, im_scale[iid]))
                if rigged:
                    rb = prob.add_residual_block(cf.RigReprojErrorCost(model, cov, uv), tie_loss, [X, *blocks])
                else:
                    rb = prob.add_residual_block(cf.ReprojErrorCost(model, cov, uv), tie_loss, [X, *blocks])
                groups['tie'].append(rb); gstation[t]['tie'].append(rb)
        print(f"{t}: tie residual blocks {len(gstation[t]['tie'])}", flush=True)
    # ---- deck: one point per target
    SurveyTie = survey_tie_class()
    Xd = {k: np.ascontiguousarray(P[k].copy(), dtype=np.float64) for k in TARGETS}
    Tg = np.zeros(7, dtype=np.float64)            # RNAV <- survey (identity: the survey is the datum)
    CL_OF.clear(); CL_T.clear(); CL_MEMBERS.clear()
    for i_, grp in enumerate(filter(None, a.clusters.split(';'))):
        nm = f'C{i_}:' + grp
        CL_T[nm] = np.zeros(7, dtype=np.float64); CL_MEMBERS[nm] = grp.split(',')
        for k in grp.split(','): CL_OF[k] = nm
    seen = set()
    for s in S:
        t = s['tag']
        for o in s['deck']:
            im = s['images'][o['image']]
            fr = s['frames'][im['frame']]
            rig = s['rigs'][fr['rig']]
            c = s['cams'][im['camera']]
            cov = np.eye(2) * (SIG_DECK_PX / im['scale']) ** 2
            X = Xd[o['target']]
            seen.add(o['target'])
            OBS['deck'].append((t, o['image'], X, o['uv'], im['scale']))
            if im['camera'] == rig['ref']:
                rb = prob.add_residual_block(cf.ReprojErrorCost(c['model'], cov, o['uv']), deck_loss,
                                             [X, pose[(t, im['frame'])], cam[(t, im['camera'])]])
            else:
                rb = prob.add_residual_block(cf.RigReprojErrorCost(c['model'], cov, o['uv']), deck_loss,
                                             [X, rigblk[(t, fr['rig'], im['camera'])], pose[(t, im['frame'])], cam[(t, im['camera'])]])
            groups['deck'].append(rb); gstation[t]['deck'].append(rb)
    print('deck obs added', flush=True)
    if HOLD.get('deck_points_minus_survey_mm'):    # 17 Nov: the deck points of the held joint (no survey ties then:
        for k, d_ in HOLD['deck_points_minus_survey_mm'].items():      # a residual on held blocks alone breaks the solve)
            if k in Xd:
                Xd[k][:] = P[k] + np.asarray(d_, float) * 1e-3; HELD.append(Xd[k])
    held_ids = {id(x) for x in HELD}
    for k in sorted(seen):
        if k == 'TDF4' and a.tdf4_free:
            continue
        if id(Xd[k]) in held_ids:
            continue
        if k in set(filter(None, a.free_targets.split(','))):      # this surveyed target solved as a free point (a check on the survey)
            continue
        if a.deck == 'survey' and a.survey_sigma_mm:
            fac = dict((kv.split('=')[0], float(kv.split('=')[1])) for kv in filter(None, a.target_sigma_scale.split(',')))
            sig = np.array([float(x) for x in a.survey_sigma_mm.split(',')]) * 1e-3 * fac.get(k, 1.0) * (TDF4_MM / SURVEY_MM if k == 'TDF4' else 1.0)
        elif a.deck == 'survey':
            sig = (TDF4_MM if k == 'TDF4' else SURVEY_MM) * 1e-3
        else:
            sig = max(a.deck_free_mm, TDF4_MM if k == 'TDF4' else 0) * 1e-3
        Tk = CL_T[CL_OF[k]] if k in CL_OF else Tg
        st_ = keep(SurveyTie(P[k], 1.0, a.cluster_scale and k in CL_OF)); st_.sig = np.broadcast_to(np.asarray(sig, float), (3,)).copy()
        SURVEY_SIG[k] = st_.sig.tolist()
        groups['survey'].append(prob.add_residual_block(st_, None, [Xd[k], Tk]))
    if prob.has_parameter_block(Tg):
        prob.set_manifold(Tg, pyceres.SubsetManifold(7, [6]))
    used = [c_ for c_ in CL_T if prob.has_parameter_block(CL_T[c_])]
    for c_ in used:
        if not a.cluster_scale:
            prob.set_manifold(CL_T[c_], pyceres.SubsetManifold(7, [6]))
    if used:                                      # gauge: the rover frame is the mean of the cluster transforms
        n_ = len(used)
        def fg(ps, n_=n_):
            m = sum(np.asarray(p_[:6]) for p_ in ps) / n_
            return np.r_[m[:3] / 1e-7, m[3:6] / 1e-7]
        prob.add_residual_block(keep(PyCost(fg, [7] * n_, 6)), None, [CL_T[c_] for c_ in used])
        print('clusters:', {c_: CL_MEMBERS[c_] for c_ in used}, 'scale free' if a.cluster_scale else 'rigid', flush=True)
    if a.deck == 'survey' and prob.has_parameter_block(Tg):
        prob.set_parameter_block_constant(Tg)
    print('survey added', flush=True)
    VFX, ARCH = {}, {}
    if a.vf:
        VFX, ARCH = add_vf(a, S, prob, pose, rigblk, cam, Xd, groups)
    if a.bar and ARCH:
        add_bar(a, prob, ARCH, groups)
    # ---- manifolds and priors
    _seen = {id(x) for x in HELD}                 # 17 Nov: no unit-quaternion term on a held pose (held blocks alone)
    for arr in pose.values():
        if id(arr) not in _seen and prob.has_parameter_block(arr):
            _seen.add(id(arr))
            prob.add_residual_block(keep(UnitQ()), None, [arr])
    CAM0.clear()
    for k_, c in cam.items():
        if prob.has_parameter_block(c):
            key_ = str(S_by_tag[k_[0]]['cams'][k_[1]]['key']) if k_[0] in S_by_tag and k_[1] in S_by_tag[k_[0]]['cams'] else ''
            fxfy_ = (getattr(a, 'free_fxfy', False) and key_.startswith('N')) or (getattr(a, 'free_fxfy_haz', False) and key_.startswith(('F', 'R')))
            if fxfy_:
                CAM0[k_] = (key_, c.copy(), c)
            if a.nav_pp != 'off' and key_[:2] in ('NL', 'NR'):               # 18 Dec 2026: a station Navcam camera
                nav_pp_free(prob, c, key_[1], float(S_by_tag[k_[0]]['cams'][k_[1]]['width']) / 5120.0, fxfy_)
            elif a.nav_pp != 'off' and k_[0] == 'ARCH' and k_[1] in ARCH and ARCH[k_[1]]['rec'].get('eye') in ('L', 'R'):
                nav_pp_free(prob, c, ARCH[k_[1]]['rec']['eye'], 1.0)        # an archive frame's camera (full-res px)
            elif fxfy_:
                prob.set_manifold(c, pyceres.SubsetManifold(len(c), list(range(2, len(c)))))
            else:
                prob.set_parameter_block_constant(c)
    if a.nav_pp != 'off':
        for e_ in 'LR':
            if e_ in NAVPPCTX['used']:
                if a.nav_pp == 'R' and e_ == 'L':
                    prob.set_parameter_block_constant(NAVPP[e_])
                elif NAVPPCTX['sigma'] > 0:
                    prob.add_residual_block(keep(PPPrior(NAVPPCTX['sigma'])), None, [NAVPP[e_]])
        print(f"--nav-pp {a.nav_pp}: {len(NAVPPCTX['ties'])} Navcam cameras tied to their eye's offset "
              f"(tie {NAVPPCTX['tie']:g} px, prior {NAVPPCTX['sigma']:g} px)", flush=True)
    done = set()
    rig_start = {}
    held_ids = {id(x) for x in HELD}
    for k, arr in rigblk.items():
        if id(arr) in done or not prob.has_parameter_block(arr):
            continue
        done.add(id(arr))
        if id(arr) in held_ids:                   # 17 Nov: a held rig (a Hazcam mount's): no prior on it
            rig_start[k] = arr.copy()
            continue
        rig_start[k] = arr.copy()
        C0 = -qR(arr).T @ arr[4:7]
        groups['rigprior'].append(prob.add_residual_block(
            cf.AbsolutePosePositionPriorCost(np.eye(3) * RIG_T_SIGMA ** 2, C0), None, [arr]))
        nav = str(rigkey[k]).startswith('N')
        prob.set_manifold(arr, pyceres.SubsetManifold(7, [1, 2, 3] if (nav and a.rigrot == 'pitch') else [3]))
    print('rigs set', flush=True)
    bshared = None
    if a.navrig == 'baseline':
        b = [np.linalg.norm(rigblk[k][4:7]) for k in nav_keys]
        bshared = np.array([float(np.median(b))], dtype=np.float64)
        for k in nav_keys:                        # start every rig at the common length (direction kept)
            rigblk[k][4:7] *= bshared[0] / np.linalg.norm(rigblk[k][4:7])
        sb = 5e-6
        for k in nav_keys:
            groups.setdefault('beq', []).append(prob.add_residual_block(
                keep(PyCost(lambda ps: np.array([(np.linalg.norm(ps[0][4:7]) - ps[1][0]) / sb]), [7, 1], 1)), None,
                [rigblk[k], bshared]))
    # ---- the chain
    chain = None
    if a.chain != 'off':
        chain = setup_chain(a, S, prob, pose, rigblk, groups)
        GT[:] = 0.0
        if HOLD.get('chain'):
            hold_chain(HOLD['chain'], chain)
        if ARCH:
            add_archive_chain(a, chain, ARCH, prob, groups)
        if getattr(a, 'zlink', False):
            setup_zchain(a, S, prob, pose, chain, groups)
        if prob.has_parameter_block(GT) and not getattr(a, 'chain_pos_tilt', False):
            prob.set_parameter_block_constant(GT)
        if prob.has_parameter_block(KS):
            if a.chain_angle_scale == 'off':
                prob.set_parameter_block_constant(KS)
            elif a.chain_angle_scale == 'el':
                prob.set_manifold(KS, pyceres.SubsetManifold(2, [0]))
        for e_ in 'LR':
            if prob.has_parameter_block(QT[e_]) and not a.chain_qT:
                prob.set_parameter_block_constant(QT[e_])
    POSES['pose'], POSES['rig'] = pose, rigblk
    nheld = 0
    for arr_ in {id(x): x for x in HELD}.values():
        if prob.has_parameter_block(arr_):
            prob.set_parameter_block_constant(arr_); nheld += 1
    if HOLD:
        print(f"held: {nheld} parameter blocks", flush=True)
    # ---- solve
    opt = pyceres.SolverOptions()
    opt.linear_solver_type = pyceres.LinearSolverType.SPARSE_SCHUR
    opt.num_threads = 2
    opt.max_num_iterations = a.iters
    opt.function_tolerance = 1e-9
    opt.minimizer_progress_to_stdout = True
    summ = pyceres.SolverSummary()
    print('report0', flush=True)
    CTX = dict(pose=pose, cam=cam)
    rep0 = report(a, S, prob, groups, gstation, rigblk, rigkey, nav_keys, Xd, Tg, P, chain, None, CTX)
    t0 = time.time()
    pyceres.solve(opt, prob, summ)
    print(summ.BriefReport(), f"{time.time() - t0:.0f} s", flush=True)
    rep = report(a, S, prob, groups, gstation, rigblk, rigkey, nav_keys, Xd, Tg, P, chain, summ, CTX)
    rep['start'] = {k: rep0[k] for k in ('cost', 'rms_px', 'nav_baselines', 'by_station')}
    rep['args'] = {k: v for k, v in vars(a).items()}
    if bshared is not None:
        rep['shared_baseline_mm'] = float(bshared[0] * 1e3)
    if a.vf:
        rep['vf'] = vf_report(VFX, ARCH, Xd, P)
        if a.vf_stats:
            rep['vf_stats'] = vf_stats(S, CTX['pose'], rigblk, CTX['cam'], VFX, ARCH)
            print(f"vf stats: {len(rep['vf_stats'])} VFs", flush=True)
    if a.fhaz_shared and shp is not None:
        rep['fhaz_mount'] = {'pose': [float(x) for x in shp], 'rig': [float(x) for x in shr] if shr is not None else None}
    if getattr(a, 'rhaz_shared', False) and rhp is not None:
        rep['rhaz_mount'] = {'pose': [float(x) for x in rhp], 'rig': [float(x) for x in rhr] if rhr is not None else None}
    if ZCH or ZRIG or ZPAIRS:
        rep['zlink'] = zlink_report(a, S, rigblk, rigkey, chain, CTX)
        print('zlink:', json.dumps({k: v for k, v in rep['zlink'].items() if k != 'pairs'}, default=float)[:3000], flush=True)
    if a.nav_pp != 'off':
        fr_ = [e_ for e_ in 'LR' if e_ in NAVPPCTX['used'] and not (a.nav_pp == 'R' and e_ == 'L')]
        sd_, corr_ = {}, None
        tie_ = [float(np.abs(t_.res(c_, NAVPP[e_]) * t_.sig).max()) for t_, c_, e_ in NAVPPCTX['ties']]
        rep['nav_pp'] = {'mode': a.nav_pp, 'unit': 'full-resolution px (5120 x 3840)',
                         'offset_px': {e_: [float(NAVPP[e_][0]), float(NAVPP[e_][1])] for e_ in 'LR'},
                         'formal_sd_px': None, 'correlation': None,
                         'R_minus_L_px': [float(NAVPP['R'][0] - NAVPP['L'][0]), float(NAVPP['R'][1] - NAVPP['L'][1])],
                         'prior_sigma_px': NAVPPCTX['sigma'], 'tie_px': NAVPPCTX['tie'], 'cameras_tied': len(tie_),
                         'by_eye': {e_: sum(1 for x_ in NAVPPCTX['ties'] if x_[2] == e_) for e_ in 'LR'},
                         'largest_tie_residual_px': max(tie_) if tie_ else None}
        print('nav pp:', json.dumps(rep['nav_pp']), flush=True)
        json.dump(rep, open(a.out, 'w'), indent=1, default=float)      # the result is on disk before the covariance is tried
        try:                                       # the formal sd, where asked for and this Ceres build gives a covariance
            if not a.nav_pp_cov:
                fr_ = []
            cv_ = pyceres.Covariance(pyceres.CovarianceOptions())
            prs_ = [(NAVPP[x_], NAVPP[y_]) for i_, x_ in enumerate(fr_) for y_ in fr_[i_:]]
            if fr_ and cv_.compute(prs_, prob):
                C_ = np.zeros((2 * len(fr_), 2 * len(fr_)))
                for i_, x_ in enumerate(fr_):
                    for j_, y_ in enumerate(fr_):
                        if j_ >= i_:
                            b_ = np.asarray(cv_.get_covariance_block(NAVPP[x_], NAVPP[y_]), float).reshape(2, 2)
                            C_[2 * i_:2 * i_ + 2, 2 * j_:2 * j_ + 2] = b_
                            C_[2 * j_:2 * j_ + 2, 2 * i_:2 * i_ + 2] = b_.T
                d_ = np.sqrt(np.clip(np.diag(C_), 0, None))
                sd_ = {x_: [float(d_[2 * i_]), float(d_[2 * i_ + 1])] for i_, x_ in enumerate(fr_)}
                with np.errstate(divide='ignore', invalid='ignore'):
                    corr_ = {'order': [f'{x_}_{q_}' for x_ in fr_ for q_ in ('cx', 'cy')], 'matrix': (C_ / np.outer(d_, d_)).round(3).tolist()}
        except Exception as e_:                    # noqa: BLE001
            print('nav pp: no covariance (%s: %s)' % (type(e_).__name__, e_), flush=True)
        if sd_:
            rep['nav_pp'].update(formal_sd_px=sd_, correlation=corr_)
            print('nav pp (with the formal sd):', json.dumps(rep['nav_pp']), flush=True)
    json.dump(rep, open(a.out, 'w'), indent=1, default=float)
    print(json.dumps({k: rep[k] for k in ('cost', 'rms_px', 'deck_rms_by_station', 'deck_points_minus_survey_mm')}, indent=1, default=float))
    for k, v in rep['nav_baselines'].items():
        print(k, v)
    if chain:
        print(json.dumps(rep['chain'], indent=1, default=float)[:3000])


ENC = {}


def load_encoder(a, S):
    """RSM encoder angles by product stem: the label index, then the station json frames; station images switched to them."""
    import glob as _g, os as _o
    if _o.path.exists(a.label_index):
        for k, v in json.load(open(a.label_index)).items():
            r = v.get('rsm') or {}
            if r.get('az_encoder') is not None and r.get('el_encoder') is not None:
                ENC[k] = (float(r['az_encoder']), float(r['el_encoder']))
    d0 = _o.path.dirname(_o.path.abspath(a.data))
    for fn in _g.glob(_o.path.join(d0, 'st_*.json')):
        for f in json.load(open(fn)).get('frames', []):
            r = f.get('rsm') or {}
            if r.get('az_encoder') is not None:
                ENC.setdefault(f['name'].rsplit('.', 1)[0], (float(r['az_encoder']), float(r['el_encoder'])))
    n = miss = 0
    for s_ in S:
        for im in s_['images'].values():
            if im.get('az') is None:
                continue
            e = ENC.get(im['name'].rsplit('.', 1)[0])
            if e is None:
                im['az'] = im['el'] = None; miss += 1
            else:
                im['az_resolver'], im['el_resolver'] = im['az'], im['el']
                im['az'], im['el'] = e; n += 1
    print(f"chain angles: encoder for {n} station images, {miss} without (left out of the chain); index {len(ENC)} stems", flush=True)


def setup_chain(a, S, prob, pose, rigblk, groups):
    """Pan-tilt chain priors per Navcam frame; start from a fit to the start poses."""
    from scipy.optimize import least_squares
    srot, spos = a.chain_rot_mdeg / MD, a.chain_pos_mm * 1e-3
    fr_list = []                       # (tag, fid, az, el, rig key of NR or None)
    RONLY = set()                      # frames posed by the right Navcam alone
    cx = set(filter(None, getattr(a, 'chain_exclude', '').split(',')))
    for s in S:
        t = s['tag']
        if t in cx:
            continue
        for fid, f in s['frames'].items():
            ims = [im for im in s['images'].values() if im['frame'] == fid]
            if not ims or not str(s['cams'][ims[0]['camera']]['key']).startswith('N'):
                continue
            az, el = ims[0].get('az'), ims[0].get('el')
            if az is None or el is None:
                continue
            FRT[(t, fid)] = ims[0].get('T')
            rig = s['rigs'][f['rig']]
            if str(s['cams'][rig['ref']]['key']).startswith('NR'):     # NR-only rig: the frame pose is the right camera's
                RONLY.add((t, fid))
                fr_list.append((t, fid, float(az), float(el), None))
                continue
            nr = next(iter(rig['sensors'])) if rig['sensors'] else None
            fr_list.append((t, fid, float(az), float(el), (t, f['rig'], nr) if nr is not None else None))
    tags = sorted({x[0] for x in fr_list})
    def eye_pose(p, rk, eye):
        R, tt = qR(p), np.asarray(p[4:7])
        if eye == 'R':
            Rr, tr = qR(rigblk[rk]), rigblk[rk][4:7]
            R, tt = Rr @ R, Rr @ tt + tr
        return R, -R.T @ tt
    # frames whose block position the station's own chain fit does not support (A1's rule: > max(2 mm, 3 x median);
    # e.g. horizon frames, whose positions the terrain does not hold) are left out of the position term
    drop_pos = set()
    def _pfit(x, oo):
        return np.concatenate([np.r_[x[0:2], 0] + Rz(az) @ (x[2:5] + Ry(-el) @ x[5:8]) - C for az, el, C in oo])
    for t in tags:
        oo, keys = [], []
        for tt, fid, az, el, rk in fr_list:
            if tt == t and (t, fid) not in RONLY:
                R, C = eye_pose(pose[(t, fid)], rk, 'L'); oo.append((az, el, C)); keys.append(fid)
        keep_i = list(range(len(oo)))
        x0 = np.r_[0.8, 0.55, 0, -0.4, -1.9, 0, 0.6, 0.1]
        for _ in range(4):
            r = least_squares(lambda x: _pfit(x, [oo[i] for i in keep_i]), x0)
            e = np.linalg.norm(_pfit(r.x, oo).reshape(-1, 3), axis=1)
            new = [i for i in range(len(oo)) if e[i] < max(2e-3, 3 * float(np.median(e)))]
            if new == keep_i:
                break
            keep_i, x0 = new, r.x
        for i in range(len(oo)):
            if i not in keep_i:
                drop_pos.add((t, keys[i]))
    print(f"chain: {len(drop_pos)} frames left out of the position term: {sorted(drop_pos)}", flush=True)

    # start: fit Q_L, Q_R, W (shared) and P, h, c_L, c_R on the start poses
    obs = []
    for t, fid, az, el, rk in fr_list:
        if (t, fid) in RONLY:
            R, C = eye_pose(pose[(t, fid)], None, 'L')
            obs.append(('R', az, el, R, C if (t, fid) not in drop_pos else None)); continue
        for eye in ('L', 'R') if rk else ('L',):
            R, C = eye_pose(pose[(t, fid)], rk, eye)
            obs.append((eye, az, el, R, C if (t, fid) not in drop_pos else None))
    def frot(x):
        QL, QR, W = (Rot.from_rotvec(x[i:i + 3]).as_matrix() for i in (0, 3, 6))
        return np.concatenate([Rot.from_matrix(R.T @ (QL if e == 'L' else QR) @ Ry(el).T @ Rz(az).T @ W).as_rotvec()
                               for e, az, el, R, C in obs])
    best = None
    for seed in range(10):
        r = least_squares(frot, np.random.default_rng(seed).normal(0, 1.5, 9))
        if best is None or r.cost < best.cost:
            best = r
    xr = best.x
    W0 = Rot.from_rotvec(xr[6:9]).as_matrix()
    def fpos(x):
        Pxy, h, cL, cR = x[0:2], x[2:5], x[5:8], x[8:11]
        return np.concatenate([np.r_[Pxy, 0] + Rz(az) @ (h + Ry(-el) @ (cL if e == 'L' else cR)) - C for e, az, el, R, C in obs if C is not None])
    best = None
    for seed in range(6):
        g = np.random.default_rng(seed)
        r = least_squares(fpos, np.r_[0.8, 0.55, g.normal(0, 0.1, 3) + [0, 0, -1.9], g.normal(0, 0.1, 6)])
        if best is None or r.cost < best.cost:
            best = r
    xp = best.x
    print(f"chain start: rot rms {np.sqrt(np.mean(frot(xr) ** 2)) * MD:.1f} mdeg, pos rms {np.sqrt(np.mean(fpos(xp) ** 2)) * 1e3:.2f} mm", flush=True)
    W = np.ascontiguousarray(xr[6:9], dtype=np.float64)
    Pxy = np.ascontiguousarray(xp[0:2], dtype=np.float64)
    h = np.ascontiguousarray(xp[2:5], dtype=np.float64)
    c = {'L': np.ascontiguousarray(xp[5:8], dtype=np.float64), 'R': np.ascontiguousarray(xp[8:11], dtype=np.float64)}
    # h_y and c_y are one quantity: c_y is folded into h_y and held at zero
    h[1] += 0.0
    Q = {}
    for eye, i in (('L', 0), ('R', 3)):
        per_station = (a.chain == 'none') or (a.chain == 'L' and eye == 'R') or (a.chain == 'R' and eye == 'L')
        if per_station:
            Q[eye] = {t: np.ascontiguousarray(xr[i:i + 3].copy(), dtype=np.float64) for t in tags}
        else:
            q = np.ascontiguousarray(xr[i:i + 3].copy(), dtype=np.float64)
            Q[eye] = {t: q for t in tags}
    loss_r, loss_p = pyceres.HuberLoss(3.0), pyceres.HuberLoss(3.0)
    for t, fid, az, el, rk in fr_list:
        p = pose[(t, fid)]
        ronly = (t, fid) in RONLY
        for eye in ('R',) if ronly else (('L', 'R') if rk else ('L',)):
            Qe = Q[eye][t]
            if eye == 'L' or ronly:                 # the frame pose is this eye's camera
                ce = c[eye]
                T_ = FRT.get((t, fid))
                fr_ = (lambda az, el, T_: lambda ps: Rot.from_matrix(qR(ps[0]).T @ Mrot(ps[1], ps[2], az, el, ps[3], ps[4], T_)).as_rotvec() / srot)(az, el, T_)
                bl = [p, Qe, W, KS, QT[eye]]
                groups['chain_rot'].append(prob.add_residual_block(keep(PyCost(fr_, [7, 3, 3, 2, 3], 3)), loss_r, bl))
                CHAIN_FUNS['chain_rot'].append((fr_, bl, t, eye)); CHAIN_FID.append((t, fid))
                fp_ = (lambda az, el: lambda ps: (Mpos(ps[1], ps[2], ps[3], ps[4], az, el, ps[5]) - (-qR(ps[0]).T @ ps[0][4:7])) / spos)(az, el)
                if (t, fid) not in drop_pos:
                    bl = [p, Pxy, h, ce, GT, KS]
                    groups['chain_pos'].append(prob.add_residual_block(keep(PyCost(fp_, [7, 2, 3, 3, 3, 2], 3)), loss_p, bl))
                    CHAIN_FUNS['chain_pos'].append((fp_, bl, t, eye))
            else:
                rb = rigblk[rk]
                T_ = FRT.get((t, fid))
                fr_ = (lambda az, el, T_: lambda ps: Rot.from_matrix((qR(ps[1]) @ qR(ps[0])).T @ Mrot(ps[2], ps[3], az, el, ps[4], ps[5], T_)).as_rotvec() / srot)(az, el, T_)
                bl = [p, rb, Qe, W, KS, QT['R']]
                groups['chain_rot'].append(prob.add_residual_block(keep(PyCost(fr_, [7, 7, 3, 3, 2, 3], 3)), loss_r, bl))
                CHAIN_FUNS['chain_rot'].append((fr_, bl, t, 'R')); CHAIN_FID.append((t, fid))

                def fp_(ps, az=az, el=el):
                    R = qR(ps[1]) @ qR(ps[0]); tt = qR(ps[1]) @ ps[0][4:7] + ps[1][4:7]
                    return (Mpos(ps[2], ps[3], ps[4], ps[5], az, el, ps[6]) - (-R.T @ tt)) / spos
                if (t, fid) not in drop_pos:
                    bl = [p, rb, Pxy, h, c['R'], GT, KS]
                    groups['chain_pos'].append(prob.add_residual_block(keep(PyCost(fp_, [7, 7, 2, 3, 3, 3, 2], 3)), loss_p, bl))
                    CHAIN_FUNS['chain_pos'].append((fp_, bl, t, 'R'))
    for e in (('L',) if getattr(a, 'free_sep', False) else ('L', 'R')):
        prob.set_manifold(c[e], pyceres.SubsetManifold(3, [1]))       # c_y folded into h_y (with --free-sep only c_L,y: the eye separation is free)
    return dict(W=W, P=Pxy, h=h, c=c, Q=Q, frames=fr_list, start={'rot': xr.tolist(), 'pos': xp.tolist()})


NAVLAW = {}
NAVLAW_LOG = []


def nav_law_setup(a):
    """--nav-law: load the law and RPP's camera_at; the law's pp(T) slopes are then what --nav-pp-T off takes out of the
    archive frames (NAVJOINT must be the same folder: checked)."""
    if a.rpp_src:
        sys.path.insert(0, a.rpp_src)
    try:
        from rpp.calib.constrain import camera_at as rpp_camera_at
    except Exception as e:                         # noqa: BLE001
        raise SystemExit(f"--nav-law: RPP's camera_at could not be imported (--rpp-src {a.rpp_src!r}): {e}")
    d = os.path.abspath(a.nav_law)
    files = {e: json.load(open(os.path.join(d, f'M2020_N{e}_fisheye_tangential.json'))) for e in 'LR'}
    if os.path.abspath(_EC.NAVJOINT) != d:
        raise SystemExit(f"--nav-law {d}: set NAVJOINT to the same folder (now {_EC.NAVJOINT}) so the archive frames and the "
                         f"pp(T) slopes are the same law's")
    NAVLAW.update(dir=d, files=files, camera_at=rpp_camera_at)
    print(f"--nav-law: station and archive Navcam cameras from {d} (RPP camera_at)", flush=True)


def nav_law_camera(eye, T, sol, c, tag):
    """The law's camera of eye 'L' / 'R' at camera temperature T and sol, at the station camera's size (its params
    scaled by width / the law's width); None (the station's own camera kept, with a line in the log) when the models
    differ or the principal point is far from the station's (a subframe)."""
    m = NAVLAW['files'][eye]
    name, params, _ = NAVLAW['camera_at'](m, T, sol)
    if str(name).split('.')[-1].upper() not in str(c['model']).upper():
        NAVLAW_LOG.append((tag, c['key'], f'model {name} vs {c["model"]}: kept'))
        return None
    w_law = float(m.get('width') or 5120)
    k = float(c['width']) / w_law
    p = np.asarray(params, float).copy()
    p[:4] *= k
    if len(p) != len(c['params']):
        NAVLAW_LOG.append((tag, c['key'], f'{len(p)} params vs {len(c["params"])}: kept'))
        return None
    if abs(p[2] - c['params'][2]) > 50 * k or abs(p[3] - c['params'][3]) > 50 * k:
        NAVLAW_LOG.append((tag, c['key'], f"pp {p[2]:.1f},{p[3]:.1f} vs {c['params'][2]:.1f},{c['params'][3]:.1f}: kept (a subframe?)"))
        return None
    NAVLAW_LOG.append((tag, c['key'], f"T {T:+.1f} C: f {c['params'][0]:.2f} -> {p[0]:.2f}, cx {c['params'][2]:.2f} -> {p[2]:.2f}"))
    return np.ascontiguousarray(p, dtype=np.float64)


ARCH_RIG = {}


def add_vf(a, S, prob, pose, rigblk, cam, Xd, groups):
    """Vicarious fiducials as free shared points, observed in the station frames (by name) and in the archive frames;
    the archive frames get their own poses (start: their resection) and the 3 Nov Navcam law at their temperature."""
    import pycolmap
    from mppp.calib.constrain import camera_at
    if NAVLAW:                                    # 1 Dec 2026: --nav-law - the same law and RPP's camera_at for the archive frames
        camera_at = NAVLAW['camera_at']
    J = (NAVLAW['dir'] if NAVLAW else _EC.NAVJOINT) + os.sep
    cams_ = {e: json.load(open(J + f'M2020_N{e}_fisheye_tangential.json')) for e in 'LR'}
    sel = json.load(open(a.vf))
    marks = json.load(open(_EC.K('vic_marks.json')))
    src_ = {v['name']: (v if 'obs' in v else marks[str(v['id'])]) for v in sel}        # inline points (e.g. tag corners) or vic_marks ids
    VFX = {v['name']: np.ascontiguousarray(src_[v['name']]['X'], dtype=np.float64) for v in sel}
    vf_obs = {}                                   # stem -> [(name, uv)]
    for v in sel:
        for o in src_[v['name']]['obs']:
            if o['res'] < 3.0:
                vf_obs.setdefault(o['stem'], []).append((v['name'], np.array(o['uv'])))
    recs = {}
    for l in open(_EC.K('vic.jsonl')):
        r = json.loads(l)
        if 'R' in r:
            tr = list(r['target_res_px'].values())
            if len(tr) >= 4 and np.sqrt(np.mean(np.square(tr))) < 2.5:
                recs[r['stem']] = r
    station_img = {}
    for s_ in S:
        for iid, im in s_['images'].items():
            station_img[im['name'].rsplit('.', 1)[0]] = (s_, iid)
    loss = pyceres.HuberLoss(3.0)
    nst = narch = 0
    ARCH = {}
    ADDED = set()                                 # (stem, VF) already observed in a station frame
    for stem, r in recs.items():
        if HOLD and stem not in station_img:      # 17 Nov: held VF points - the archive frames add nothing
            continue
        if stem in station_img:                   # a station frame: its VF observations only (targets are there)
            s_, iid = station_img[stem]; t = s_['tag']
            im = s_['images'][iid]; fr = s_['frames'][im['frame']]; rig = s_['rigs'][fr['rig']]; c = s_['cams'][im['camera']]
            cov = np.eye(2) * (0.5 / im['scale']) ** 2
            for name, uv in vf_obs.get(stem, []):
                X = VFX[name]; ADDED.add((stem, name)); cov = vf_cov(name, im['scale'])
                if im['camera'] == rig['ref']:
                    rb = prob.add_residual_block(cf.ReprojErrorCost(c['model'], cov, uv), loss, [X, pose[(t, im['frame'])], cam[(t, im['camera'])]])
                else:
                    rb = prob.add_residual_block(cf.RigReprojErrorCost(c['model'], cov, uv), loss,
                                                 [X, rigblk[(t, fr['rig'], im['camera'])], pose[(t, im['frame'])], cam[(t, im['camera'])]])
                groups.setdefault('vf', []).append(rb); nst += 1
                OBS.setdefault('vf_station', []).append((t, iid, X, uv, im['scale'], name))
            continue
        if a.vf_group_out >= 0 and (r['site'] % 5) == a.vf_group_out:
            continue
        name_, params, _ = camera_at(cams_[r['eye']], r['T'], r['sol'])
        if getattr(a, 'nav_fy_ppm', 0):
            params = list(params); params[1] *= 1 + a.nav_fy_ppm * 1e-6
        if getattr(a, 'nav_f_T_ppm', 0) and r.get('T') is not None:
            params = list(params); g_ = 1 + a.nav_f_T_ppm * 1e-6 * (r['T'] + 20.0); params[0] *= g_; params[1] *= g_
        if getattr(a, 'nav_cx_T_common', False) and r.get('T') is not None:          # 17 Nov test, as the station cameras
            params = list(params); params[2] += cx_common_shift(r['eye'], float(r['T']))
        if getattr(a, 'nav_pp_T', 'law') == 'off' and r.get('T') is not None:     # 17 Nov: the rig_T form, as the station cameras
            d_ = pp_T_shift(r['eye'], float(r['T']), station=False)      # made with NAVJOINT's law (camera_at above)
            params = list(params); params[2] += d_[0]; params[3] += d_[1]
        model = pycolmap.CameraModelId.__members__[name_]
        cp = np.ascontiguousarray(params, dtype=np.float64)
        R = np.array(r['R']); C = np.array(r['C'])
        pa = np.ascontiguousarray(np.r_[Rot.from_matrix(R).as_quat(), -R @ C], dtype=np.float64)
        key = ('ARCH', stem)
        pose[key] = pa; cam[key] = cp
        obs = [(k, X_, np.array(uv), 0.35) for k, uv in r['targets'].items() if k in Xd for X_ in [Xd[k]]]
        obs += [(n, VFX[n], uv, (VFSIG[n] * r['scale'] if n in VFSIG else 0.5)) for n, uv in vf_obs.get(stem, [])]
        for k, X, uv, sg in obs:
            cov = np.eye(2) * (sg / r['scale']) ** 2
            rb = prob.add_residual_block(cf.ReprojErrorCost(model, cov, uv), loss, [X, pa, cp])
            groups.setdefault('arch_target' if k in Xd else 'vf', []).append(rb)
            OBS.setdefault('arch', []).append((stem, k, X, uv, r['scale']))
        ARCH[stem] = dict(rec=r, pose=pa, cam=cp, model=model, name=name_, params=params)
        narch += 1
    if getattr(a, 'vf_station', ''):           # VF marks measured in the station frames themselves (vf_station.py)
        for l in open(a.vf_station):
            q = json.loads(l)
            if q['stem'] not in station_img:
                continue
            s_, iid = station_img[q['stem']]; t = s_['tag']
            im = s_['images'][iid]; fr = s_['frames'][im['frame']]; rig = s_['rigs'][fr['rig']]; c = s_['cams'][im['camera']]
            if getattr(a, 'no_zvf', False) and str(c['key']).startswith('Z'):
                continue
            cov = np.eye(2) * (0.5 / im['scale']) ** 2
            D_ = {k: np.subtract(m['uv_full'], m['pred_full']) for k, m in q['marks'].items()}
            mu = np.median(np.array(list(D_.values())), 0) if len(D_) >= 4 else np.zeros(2)
            for name, m in q['marks'].items():
                good = np.hypot(*(D_[name] - mu)) < 2.0 and np.hypot(*D_[name]) < 5.0 and m['contrast'] > 12.0
                if not good or name not in VFX or (q['stem'], name) in ADDED:
                    continue
                ADDED.add((q['stem'], name))
                X = VFX[name]; uv = np.array(m['uv_full']); cov = vf_cov(name, im['scale'])
                if im['camera'] == rig['ref']:
                    rb = prob.add_residual_block(cf.ReprojErrorCost(c['model'], cov, uv), loss, [X, pose[(t, im['frame'])], cam[(t, im['camera'])]])
                else:
                    rb = prob.add_residual_block(cf.RigReprojErrorCost(c['model'], cov, uv), loss,
                                                 [X, rigblk[(t, fr['rig'], im['camera'])], pose[(t, im['frame'])], cam[(t, im['camera'])]])
                groups.setdefault('vf', []).append(rb); nst += 1
                OBS.setdefault('vf_station', []).append((t, iid, X, uv, im['scale'], name))
    print(f"VF: {len(VFX)} points; {nst} observations in station frames; {narch} archive frames", flush=True)
    vh = (HOLD.get('vf') or {}).get('points_mm') or {}
    for name, X in VFX.items():                    # 17 Nov: the VF points of the held joint
        if name in vh:
            X[:] = np.asarray(vh[name], float) * 1e-3; HELD.append(X)
    # archive stereo pairs: one mission rig (NR from NL) with a temperature term on its length
    by = {}
    for stem, A_ in ARCH.items():
        by.setdefault(A_['rec']['stem'].split('_')[2] + '_' + A_['rec']['stem'].split('_')[3][:3], {})[A_['rec']['eye']] = A_
    pairs = [(v['L'], v['R']) for v in by.values() if 'L' in v and 'R' in v]
    rel = []
    for L_, R_ in pairs:
        RL, RR = qR(L_['pose']), qR(R_['pose'])
        CL, CR = -RL.T @ L_['pose'][4:7], -RR.T @ R_['pose'][4:7]
        rel.append((RR @ RL.T, RR @ (CL - CR)))
    if rel:
        Rm = Rot.concatenate([Rot.from_matrix(x[0]) for x in rel]).mean()
        tm = np.median(np.array([x[1] for x in rel]), 0)
        rig = np.ascontiguousarray(np.r_[Rm.as_quat(), tm], dtype=np.float64)
        alpha = np.zeros(1, dtype=np.float64)
        srr, srt = 2.0 / MD, 0.05e-3
        for L_, R_ in pairs:
            T_ = float(L_['rec']['T'] if L_['rec']['T'] is not None else -15.0)
            def f(ps, T_=T_):
                RL, RR, Rg = qR(ps[0]), qR(ps[1]), qR(ps[2])
                CL, CR = -RL.T @ ps[0][4:7], -RR.T @ ps[1][4:7]
                er = Rot.from_matrix(Rg.T @ RR @ RL.T).as_rotvec() / srr
                et = (RR @ (CL - CR) - ps[2][4:7] * (1 + ps[3][0] * 1e-6 * (T_ + 15.0))) / srt
                return np.r_[er, et]
            groups.setdefault('arch_rig', []).append(prob.add_residual_block(keep(PyCost(f, [7, 7, 7, 1], 6)), pyceres.HuberLoss(3.0),
                                                                             [L_['pose'], R_['pose'], rig, alpha]))
        prob.set_manifold(rig, pyceres.SubsetManifold(7, [3]))
        ARCH_RIG.update(rig=rig, alpha=alpha, pairs=len(pairs))
        print(f"archive pairs: {len(pairs)}; start rig baseline {np.linalg.norm(tm) * 1e3:.3f} mm", flush=True)
    for A_ in ARCH.values():
        prob.set_parameter_block_constant(A_['cam'])
    return VFX, ARCH


def add_bar(a, prob, ARCH, groups):
    """The differential bar: in each archive pair that sees both ends (bar.jsonl rows that passed the turn gate), LDIFF and
    RDIFF are two free points (they move with the suspension), observed in both eyes, with their distance tied to the survey."""
    import pycolmap
    BAR = F.survey_nav_m(['LDIFF', 'RDIFF']); L0 = float(np.linalg.norm(BAR['LDIFF'] - BAR['RDIFF']))
    piv = 0.5 * (BAR['LDIFF'] + BAR['RDIFF']); sg = a.bar_sigma_mm * 1e-3
    loss = pyceres.HuberLoss(3.0); n = 0
    for l in open(a.bar):
        r = json.loads(l)
        if 'B_mm' not in r or r['L'] not in ARCH or r['R'] not in ARCH:
            continue
        th = np.radians(r.get('turn_deg') or 0.0)
        X = {k: np.ascontiguousarray(piv + Rz(th) @ (BAR[k] - piv), dtype=np.float64) for k in BAR}
        for e, st in (('L', r['L']), ('R', r['R'])):
            A_ = ARCH[st]; cov = np.eye(2) * (0.35 / A_['rec']['scale']) ** 2
            for k in BAR:
                uv = np.array(r['det'][f'{e}/{k}']['uv'], float)
                rb = prob.add_residual_block(cf.ReprojErrorCost(A_['model'], cov, uv), loss, [X[k], A_['pose'], A_['cam']])
                groups.setdefault('bar', []).append(rb); OBS.setdefault('bar', []).append((st, k, X[k], uv, A_['rec']['scale']))
        fd = (lambda ps, L0=L0, sg=sg: np.array([(np.linalg.norm(ps[0] - ps[1]) - L0) / sg]))
        groups.setdefault('bar_len', []).append(prob.add_residual_block(keep(PyCost(fd, [3, 3], 1)), None, [X['LDIFF'], X['RDIFF']]))
        BAR_PTS.append((r['L'], X, L0)); n += 1
    print(f"bar: {n} archive pairs with LDIFF and RDIFF, length tie {a.bar_sigma_mm} mm", flush=True)


def add_archive_chain(a, chain, ARCH, prob, groups):
    """Chain priors for the archive frames (each eye its own pose), with the station chain's shared terms."""
    srot, spos = a.chain_rot_mdeg / MD, a.chain_pos_mm * 1e-3
    W, Pxy, h, c = chain['W'], chain['P'], chain['h'], chain['c']
    Qs = {e: next(iter(chain['Q'][e].values())) for e in 'LR'}
    lr, lp = pyceres.HuberLoss(3.0), pyceres.HuberLoss(3.0)
    for stem, A_ in ARCH.items():
        r = A_['rec']; e = r['eye']; az, el = r['az'], r['el']; p = A_['pose']
        if a.chain_angles == 'encoder':
            enc = ENC.get(stem)
            if enc is None:
                continue
            az, el = enc
        T_ = r.get('T')
        fr_ = (lambda az, el, T_: lambda ps: Rot.from_matrix(qR(ps[0]).T @ Mrot(ps[1], ps[2], az, el, ps[3], ps[4], T_)).as_rotvec() / srot)(az, el, T_)
        bl = [p, Qs[e], W, KS, QT[e]]
        groups['chain_rot'].append(prob.add_residual_block(keep(PyCost(fr_, [7, 3, 3, 2, 3], 3)), lr, bl))
        CHAIN_FUNS['chain_rot'].append((fr_, bl, 'ARCH', e)); CHAIN_FID.append(('ARCH', r.get('stem')))
        fp_ = (lambda az, el: lambda ps: (Mpos(ps[1], ps[2], ps[3], ps[4], az, el, ps[5]) - (-qR(ps[0]).T @ ps[0][4:7])) / spos)(az, el)
        bl = [p, Pxy, h, c[e], GT, KS]
        groups['chain_pos'].append(prob.add_residual_block(keep(PyCost(fp_, [7, 2, 3, 3, 3, 2], 3)), lp, bl))
        CHAIN_FUNS['chain_pos'].append((fp_, bl, 'ARCH', e))


def vf_report(VFX, ARCH, Xd, P):
    out = {'points_mm': {k: (v * 1e3).tolist() for k, v in VFX.items()},
           'TDF4_mm': (Xd['TDF4'] * 1e3).tolist(), 'TDF4_survey_mm': (P['TDF4'] * 1e3).tolist()}
    res = {}
    for stem, k, X, uv, sc in OBS.get('arch', []):
        A_ = ARCH[stem]; R = qR(A_['pose']); t = A_['pose'][4:7]
        from mppp.calib import fiducials as F_
        pj = A_.setdefault('pj', F_.Projector(A_['name'], A_['params']))
        e = pj((R @ X + t)[None])[0] - uv
        res.setdefault(k, []).append(float(np.hypot(*e) * sc))
    out['arch_res_native_px'] = {k: {'rms': float(np.sqrt(np.mean(np.square(v)))), 'median': float(np.median(v)), 'n': len(v)} for k, v in res.items()}
    out['arch_frames'] = len(ARCH)
    if ARCH_RIG:
        out['arch_rig'] = {'baseline_mm_at_m15C': float(np.linalg.norm(ARCH_RIG['rig'][4:7]) * 1e3),
                           'alpha_ppm_per_C': float(ARCH_RIG['alpha'][0]), 'pairs': ARCH_RIG['pairs'],
                           'rotvec_mdeg': (Rot.from_quat(ARCH_RIG['rig'][:4] / np.linalg.norm(ARCH_RIG['rig'][:4])).as_rotvec() * MD).tolist()}
    return out


def vf_stats(S, pose, rigblk, cam, VFX, ARCH, h=1e-5, fx_full=2950.0):
    """Per VF, at the solution: residuals (full-res px) of its station and archive observations, by eye and by mission
    half; the stations, sols and frames that see it; its median range from the Navcam; the 3 x 3 covariance of its
    position from its own observations alone (J'WJ inverse, each observation at its VF's sigma; poses, rigs and cameras
    held) with the along-view and across-view sd in mm and as px at its range."""
    by = {s_['tag']: s_ for s_ in S}
    rows = {}
    def add(name, res, J, sig, eye, sol, tag, C):
        r_ = rows.setdefault(name, {'res': [], 'J': [], 'sig': [], 'eye': [], 'sol': [], 'tag': [], 'C': []})
        r_['res'].append(res); r_['J'].append(J); r_['sig'].append(sig); r_['eye'].append(eye); r_['sol'].append(sol)
        r_['tag'].append(tag); r_['C'].append(C)
    for (t, iid, X, uv, sc, name) in OBS.get('vf_station', []):
        s_ = by[t]; im = s_['images'][iid]; fr = s_['frames'][im['frame']]; rig = s_['rigs'][fr['rig']]
        p = pose[(t, im['frame'])]; R, tt = qR(p), p[4:7]
        if im['camera'] != rig['ref']:
            rb = rigblk[(t, fr['rig'], im['camera'])]; R, tt = qR(rb) @ R, qR(rb) @ tt + rb[4:7]
        c = s_['cams'][im['camera']]
        pj = F.Projector(c['model'].name, cam[(t, im['camera'])], c['width'], c['height'])
        f_ = lambda Xw: pj((R @ Xw + tt)[None])[0]
        u0 = f_(np.asarray(X, float))
        J = np.stack([(f_(np.asarray(X, float) + h * e_) - u0) / h for e_ in np.eye(3)], 1)
        sg = VFSIG.get(name, 0.5 / im['scale'])
        add(name, u0 - np.asarray(uv, float), J, sg, str(c['key'])[1:2] or im.get('eye', '?'), im['sol'], t, -R.T @ tt)
    for (stem, k, X, uv, sc) in OBS.get('arch', []):
        if k not in VFX or stem not in ARCH:
            continue
        A_ = ARCH[stem]; R = qR(A_['pose']); tt = A_['pose'][4:7]
        pj = A_.setdefault('pj', F.Projector(A_['name'], A_['params']))
        f_ = lambda Xw: pj((R @ Xw + tt)[None])[0]
        u0 = f_(np.asarray(X, float))
        J = np.stack([(f_(np.asarray(X, float) + h * e_) - u0) / h for e_ in np.eye(3)], 1)
        sg = VFSIG.get(k, 0.5 / sc)
        add(k, u0 - np.asarray(uv, float), J, sg, A_['rec'].get('eye', '?'), A_['rec'].get('sol'), 'ARCH', -R.T @ tt)
    out = {}
    sols_all = [x for r_ in rows.values() for x in r_['sol'] if x is not None]
    mid = float(np.median(sols_all)) if sols_all else 1000.0
    for name, r_ in rows.items():
        res = np.array(r_['res']); J = np.array(r_['J']); w = 1.0 / np.square(np.array(r_['sig']))
        e = np.hypot(res[:, 0], res[:, 1])
        N = sum(wi * Ji.T @ Ji for wi, Ji in zip(w, J))
        try:
            cov_m2 = np.linalg.inv(N)
        except np.linalg.LinAlgError:
            cov_m2 = np.full((3, 3), np.nan)
        X = np.asarray(VFX[name], float); Cs = np.array(r_['C'])
        rng = float(np.median(np.linalg.norm(Cs - X, axis=1)))
        v = X - np.median(Cs, 0); v /= np.linalg.norm(v)
        P_ = np.eye(3) - np.outer(v, v)
        sd_along = float(np.sqrt(max(v @ cov_m2 @ v, 0)))
        sd_across = float(np.sqrt(max(np.trace(P_ @ cov_m2 @ P_) / 2.0, 0)))
        eyes = np.array(r_['eye']); sol = np.array([np.nan if x is None else float(x) for x in r_['sol']])
        st = [x for x in r_['tag'] if x != 'ARCH']
        def mean_res(m):
            return [float(np.mean(res[m, 0])), float(np.mean(res[m, 1]))] if m.any() else None
        def se(m):
            return float(np.std(e[m]) / np.sqrt(max(m.sum(), 1))) if m.any() else None
        mL, mR = eyes == 'L', eyes == 'R'
        m1, m2 = sol < mid, sol >= mid
        out[name] = {'X_mm': (X * 1e3).tolist(), 'n_obs': int(len(e)), 'n_station_obs': len(st), 'stations': len(set(st)),
                     'n_archive_obs': int(sum(1 for x in r_['tag'] if x == 'ARCH')),
                     'sols': [float(np.nanmin(sol)), float(np.nanmax(sol))] if np.isfinite(sol).any() else None,
                     'sigma_px': float(np.median(r_['sig'])),
                     'rms_px': float(np.sqrt(np.mean(e ** 2))), 'median_px': float(np.median(e)),
                     'mad_px': float(1.4826 * np.median(np.abs(e - np.median(e)))),
                     'mean_res_L_px': mean_res(mL), 'mean_res_R_px': mean_res(mR), 'n_L': int(mL.sum()), 'n_R': int(mR.sum()),
                     'se_L_px': se(mL), 'se_R_px': se(mR),
                     'mean_res_first_half_px': mean_res(m1), 'mean_res_second_half_px': mean_res(m2), 'mission_mid_sol': mid,
                     'n_first_half': int(m1.sum()), 'n_second_half': int(m2.sum()),
                     'range_m': rng, 'view_dir': v.tolist(),
                     'sd_along_mm': sd_along * 1e3, 'sd_across_mm': sd_across * 1e3,
                     'sd_across_px_at_range': sd_across / rng * fx_full, 'cov_mm2': (cov_m2 * 1e6).tolist()}
    return out


# ---------------------------------------------------------------- 17 Nov 2026: held values and the Mastcam-Z link
HOLD = {}                                    # the --hold joint result
HELD = []                                    # parameter blocks held at it
ZPAIRS = {}                                  # (tag, ZL frame) -> {zoom, iL, iR}
ZRIG = {}                                    # zoom -> the shared ZL -> ZR rig (--zrig zoom)
ZCH = {}                                     # zoom -> {'Q': rotvec (3), 'c': head-frame center (3), ...}
ZCHAIN_FUNS = []                             # (fun, blocks, tag, kind, zoom)


CXT = {}


def cx_common_shift(eye, T):
    """--nav-cx-T-common: the cx change (full-res px) that turns the law's own cx slope of this eye into the mean slope
    of the two eyes, at camera temperature T (the law's T0).  The law is NAVJOINT's M2020_N{L,R}_fisheye_tangential.json."""
    if not CXT:
        for e in 'LR':
            th = json.load(open(os.path.join(_EC.NAVJOINT, f'M2020_N{e}_fisheye_tangential.json')))['thermal']
            CXT[e] = float(th['cx_px_per_degC']); CXT['T0'] = float(th.get('T0_degC', -20.0))
        CXT['common'] = 0.5 * (CXT['L'] + CXT['R'])
        print(f"cx temperature slopes: NL {CXT['L']:+.4f}, NR {CXT['R']:+.4f} px/C -> both {CXT['common']:+.4f} "
              f"(the stereo part {CXT['L'] - CXT['R']:+.4f} px/C = {(CXT['L'] - CXT['R']) / 2948.0 * MD:+.3f} mdeg/C left to the rigs)", flush=True)
    return (CXT['common'] - CXT[eye]) * (T - CXT['T0'])


PPT = {}
PPT_APPLIED = []
PPT_SOURCES = {}


def _pp_slopes_of(folder):
    """{'L': (cx, cy), 'R': (cx, cy), 'T0', 'fx_L', 'fx_R', 'folder'} of a folder's two Navcam camera files, or None."""
    try:
        out = {'folder': folder}
        for e in 'LR':
            j = json.load(open(os.path.join(folder, f'M2020_N{e}_fisheye_tangential.json')))
            th = j.get('thermal') or {}
            out[e] = (float(th.get('cx_px_per_degC') or 0.0), float(th.get('cy_px_per_degC') or 0.0))
            out['T0'] = float(th.get('T0_degC', -20.0))
            out['fx_' + e] = float(j['params'][0])
        return out
    except (OSError, ValueError, KeyError, TypeError):
        return None


def pp_T_law():
    """The law's principal-point temperature slopes (full-res px/C) and T0 of each Navcam eye - NAVJOINT's
    M2020_N{L,R}_fisheye_tangential.json, the 3 Nov law the archive frames are made with."""
    if not PPT:
        L = _pp_slopes_of(_EC.NAVJOINT)
        if L is None:
            raise SystemExit(f"--nav-pp-T off: no Navcam camera files in NAVJOINT ({_EC.NAVJOINT})")
        PPT.update(L)
        yaw = (PPT['R'][0] / PPT['fx_R'] - PPT['L'][0] / PPT['fx_L']) * MD
        pitch = -(PPT['R'][1] / PPT['fx_R'] - PPT['L'][1] / PPT['fx_L']) * MD
        print(f"Navcam form rig_T: the law's pp(T) taken out of the cameras - NL cx {PPT['L'][0]:+.4f}, cy {PPT['L'][1]:+.4f}; "
              f"NR cx {PPT['R'][0]:+.4f}, cy {PPT['R'][1]:+.4f} px/C about {PPT['T0']:g} C (as a stereo rotation: pitch "
              f"{pitch:+.3f}, yaw {yaw:+.3f} mdeg/C, left to the station rigs; the common part to the chain's qT) - "
              f"the archive frames' law (NAVJOINT)", flush=True)
    return PPT


def station_pp_law():
    """17 Nov: the slopes the station blocks were made with when the joint data do not carry them (joint data made before
    17 Nov): MPPP_CMODS's camera files (the eod run's models in use, D:\\scapes\\cmods - 13-16 Nov stations: NL cx
    +0.0353, cy +0.0151, NR cx -0.0196, cy +0.0137 px/C, not NAVJOINT's), else NAVJOINT's."""
    if 'station' not in PPT_SOURCES:
        c = os.environ.get('MPPP_CMODS') or os.environ.get('RPP_CMODS') or ''
        L = _pp_slopes_of(c) if c else None
        PPT_SOURCES['station'] = L or pp_T_law()
        src = PPT_SOURCES['station']
        print(f"Navcam form rig_T: station cameras without their own applied slopes in the joint data take "
              f"{src['folder']}'s: NL cx {src['L'][0]:+.4f}, cy {src['L'][1]:+.4f}; NR cx {src['R'][0]:+.4f}, cy "
              f"{src['R'][1]:+.4f} px/C (run_eod_late.bat --only joint --redo puts each station's own into the joint data)",
              flush=True)
    return PPT_SOURCES['station']


def pp_T_shift(eye, T, own=None, station=True):
    """--nav-pp-T off: the (cx, cy) change (full-res px) that takes the principal-point temperature terms out of a
    Navcam camera of eye 'L' / 'R' at camera temperature T: -(slope) (T - T0).  ``own``: the station block's own applied
    terms ({'NL': {'cx_px_per_degC', 'cy_px_per_degC', 'T0_degC'}, ...}, joint_load from the block's settings, 17 Nov);
    without them a station camera takes :func:`station_pp_law` and an archive frame (``station`` False) NAVJOINT's."""
    o = (own or {}).get('N' + eye) if isinstance(own, dict) else None
    if o and o.get('cx_px_per_degC') is not None:
        sx, sy, T0 = float(o.get('cx_px_per_degC') or 0.0), float(o.get('cy_px_per_degC') or 0.0), float(o.get('T0_degC', -20.0))
        PPT_SOURCES.setdefault('own', 0)
        PPT_SOURCES['own'] += 1
    else:
        L = station_pp_law() if station else pp_T_law()
        (sx, sy), T0 = L[eye], L['T0']
    return -sx * (T - T0), -sy * (T - T0)


def zoom_of(key):
    """'ZL034_F00072_s0690_ZCAM08692' -> 34"""
    k = str(key)
    return int(k[2:5]) if len(k) >= 5 and k[:2] in ('ZL', 'ZR') and k[2:5].isdigit() else None


def pair_zcam(S):
    """Each Mastcam-Z exposure (the ZL and ZR images of one spacecraft clock) as one frame: the ZL image the rig
    reference, the ZR image a rig sensor started at the pair's relative pose.  The blocks keep every Z image in a frame
    of its own (the Z stereo rig is the pipeline's virtual rig, not a COLMAP rig)."""
    n = 0
    for s in S:
        z = {}
        for iid, im in s['images'].items():
            key = str(s['cams'][im['camera']]['key'])
            if key[:2] not in ('ZL', 'ZR'):
                continue
            p_ = os.path.basename(im['name']).split('_')
            if len(p_) >= 4:
                z.setdefault((p_[2], p_[3][:3]), {})[key[1]] = iid
        nimg = {}
        for im in s['images'].values():
            nimg[im['frame']] = nimg.get(im['frame'], 0) + 1
        for d in z.values():
            if 'L' not in d or 'R' not in d:
                continue
            iL, iR = d['L'], d['R']
            fL, fR = s['images'][iL]['frame'], s['images'][iR]['frame']
            if fL == fR or nimg.get(fL) != 1 or nimg.get(fR) != 1 or fL not in s['frames'] or fR not in s['frames']:
                continue
            cL, cR = s['images'][iL]['camera'], s['images'][iR]['camera']
            if zoom_of(s['cams'][cL]['key']) != zoom_of(s['cams'][cR]['key']):
                continue
            pL, pR = np.asarray(s['frames'][fL]['pose'], float), np.asarray(s['frames'][fR]['pose'], float)
            RL, RR = qR(pL), qR(pR)
            Rrl = RR @ RL.T
            trl = pR[4:7] - Rrl @ pL[4:7]
            rid = 10_000_000 + int(iL)
            s['rigs'][rid] = dict(ref=cL, sensors={cR: np.r_[Rot.from_matrix(Rrl).as_quat(), trl]}, zpair=True)
            s['frames'][fL]['rig'] = rid
            s['images'][iR]['frame'] = fL
            del s['frames'][fR]
            ZPAIRS[(s['tag'], fL)] = dict(zoom=zoom_of(s['cams'][cL]['key']), iL=iL, iR=iR)
            n += 1
    return n


def share_zrig(rigblk, rigkey, mode):
    """--zrig zoom: one ZL -> ZR rig for every pair of a zoom (started at the mean rotation and median translation of
    the pairs); --zrig pair: each pair its own."""
    by = {}
    for k in rigblk:
        if str(rigkey[k]).startswith('ZR') and k[1] >= 10_000_000:
            by.setdefault(zoom_of(rigkey[k]), []).append(k)
    for zm, ks in sorted(by.items(), key=lambda kv: (kv[0] is None, kv[0])):
        q = np.array([rigblk[k][:4] for k in ks])
        Rm = Rot.from_quat(q).mean()
        tm = np.median(np.array([rigblk[k][4:7] for k in ks]), 0)
        if mode == 'zoom':
            shared = np.ascontiguousarray(np.r_[Rm.as_quat(), tm], dtype=np.float64)
            for k in ks:
                rigblk[k] = shared
            ZRIG[zm] = shared
        b = np.linalg.norm(np.array([rigblk[k][4:7] for k in ks]), axis=1) * 1e3
        print(f"Z{zm} rig: {len(ks)} pairs, start baseline {np.linalg.norm(tm) * 1e3:.2f} mm (pairs {b.min():.2f}..{b.max():.2f})"
              + (', one rig for all' if mode == 'zoom' else ', one per pair'), flush=True)


def hold_chain(ch, chain):
    """The mast chain of a held joint result (its report's units) into the chain blocks; all of them held."""
    chain['W'][:] = np.asarray(ch['W_mdeg'], float) / MD
    chain['P'][:] = np.asarray(ch['P_xy_mm'], float) * 1e-3
    chain['h'][:] = np.asarray(ch['h_mm'], float) * 1e-3
    for e in ('L', 'R'):
        if f'c_{e}_mm' in ch:
            chain['c'][e][:] = np.asarray(ch[f'c_{e}_mm'], float) * 1e-3
        qd = ch.get(f'Q_{e}_mdeg') or {}
        for t, q in chain['Q'][e].items():
            v = qd.get(t, next(iter(qd.values())) if qd else None)
            if v is not None:
                q[:] = np.asarray(v, float) / MD
            HELD.append(q)
        HELD.append(chain['c'][e])
    GT[:] = np.asarray(ch.get('G_pos_mdeg') or [0, 0, 0], float) / MD
    sc = ch.get('angle_scale_ppm') or {}
    KS[:] = [float(sc.get('az', 0.0)) * 1e-6, float(sc.get('el', 0.0)) * 1e-6]
    for e in ('L', 'R'):
        QT[e][:] = np.asarray((ch.get('qT_mdeg_per_C') or {}).get(e) or [0, 0, 0], float) / MD
        HELD.append(QT[e])
    HELD.extend([chain['W'], chain['P'], chain['h'], GT, KS])


def setup_zchain(a, S, prob, pose, chain, groups):
    """The ZL frames (a ZL -> ZR pair or a ZL image alone) on the mast chain: one Z mount (Q_Z, c_Z) per zoom; W, P, h,
    G and the angle scales are the Navcam chain's.  No temperature term.  Start: the mean of the frames' Q_Z and c_Z
    at the chain's start (or held) values."""
    srot = (a.zchain_rot_mdeg if a.zchain_rot_mdeg is not None else a.chain_rot_mdeg) / MD
    spos = (a.zchain_pos_mm if a.zchain_pos_mm is not None else a.chain_pos_mm) * 1e-3
    W, Pxy, h = chain['W'], chain['P'], chain['h']
    fr = []
    for s in S:
        t = s['tag']
        for fid, f in s['frames'].items():
            ref = s['rigs'][f['rig']]['ref']
            key = str(s['cams'][ref]['key'])
            if not key.startswith('ZL'):
                continue
            ims = [im for im in s['images'].values() if im['frame'] == fid and im['camera'] == ref]
            if not ims or ims[0].get('az') is None or ims[0].get('el') is None:
                continue
            fr.append((t, fid, zoom_of(key), float(ims[0]['az']), float(ims[0]['el'])))
    loss = pyceres.HuberLoss(3.0)
    zero3 = np.zeros(3)
    for zm in sorted({x[2] for x in fr if x[2] is not None}):
        sel = [x for x in fr if x[2] == zm]
        Rs, cs = [], []
        for t, fid, _, az, el in sel:
            p = pose[(t, fid)]
            R = qR(p); C = -R.T @ p[4:7]
            M = Ry(el * (1 + KS[1])).T @ Rz(az * (1 + KS[0])).T @ GR(W)
            Rs.append(R @ M.T)
            v = GR(GT).T @ (C - np.r_[Pxy, 0])
            cs.append(Ry(el * (1 + KS[1])) @ (Rz(az * (1 + KS[0])).T @ v - h))
        Q = np.ascontiguousarray(Rot.from_matrix(np.array(Rs)).mean().as_rotvec(), dtype=np.float64)
        c = np.ascontiguousarray(np.median(np.array(cs), 0), dtype=np.float64)
        rs = Rot.from_matrix(np.array(Rs)) * Rot.from_rotvec(Q).inv()
        ZCH[zm] = dict(Q=Q, c=c, n=len(sel), stations=sorted({x[0] for x in sel}),
                       start=dict(Q_mdeg=(Q * MD).tolist(), c_mm=(c * 1e3).tolist(),
                                  rot_spread_mdeg=float(np.sqrt(np.mean(np.sum(rs.as_rotvec() ** 2, 1))) * MD),
                                  pos_spread_mm=float(np.sqrt(np.mean(np.sum((np.array(cs) - c) ** 2, 1))) * 1e3)))
        for t, fid, _, az, el in sel:
            p = pose[(t, fid)]
            fr_ = (lambda az, el: lambda ps: Rot.from_matrix(qR(ps[0]).T @ Mrot(ps[1], ps[2], az, el, ps[3], zero3, None)).as_rotvec() / srot)(az, el)
            bl = [p, Q, W, KS]
            groups.setdefault('zchain_rot', []).append(prob.add_residual_block(keep(PyCost(fr_, [7, 3, 3, 2], 3)), loss, bl))
            ZCHAIN_FUNS.append((fr_, bl, t, 'rot', zm, srot * MD))
            fp_ = (lambda az, el: lambda ps: (Mpos(ps[1], ps[2], ps[3], ps[4], az, el, ps[5]) - (-qR(ps[0]).T @ ps[0][4:7])) / spos)(az, el)
            bl = [p, Pxy, h, c, GT, KS]
            groups.setdefault('zchain_pos', []).append(prob.add_residual_block(keep(PyCost(fp_, [7, 2, 3, 3, 3, 2], 3)), loss, bl))
            ZCHAIN_FUNS.append((fp_, bl, t, 'pos', zm, spos * 1e3))
        print(f"Z{zm} chain: {len(sel)} ZL frames at {ZCH[zm]['stations']}; start Q_Z {np.round(Q * MD, 1).tolist()} mdeg, "
              f"c_Z {np.round(c * 1e3, 2).tolist()} mm (frame spread {ZCH[zm]['start']['rot_spread_mdeg']:.1f} mdeg, "
              f"{ZCH[zm]['start']['pos_spread_mm']:.2f} mm)", flush=True)


def zlink_report(a, S, rigblk, rigkey, chain, ctx):
    """The Z mount per zoom (in the head frame and against NL), the Z rig per zoom (or the spread of the pair rigs), the
    Z frames about the chain, and the deck targets and VF marks in the Z frames (native = full-resolution Mastcam-Z px)."""
    out = {'n_pairs': len(ZPAIRS), 'zrig_mode': a.zrig, 'zoom': {}}
    QL = None
    if chain is not None and chain['Q'].get('L'):
        QL = GR(next(iter(chain['Q']['L'].values())))
    for zm, z in ZCH.items():
        RQ = GR(z['Q'])
        bore = RQ.T @ np.array([0.0, 0.0, 1.0])            # the Z boresight in the head frame
        d = dict(frames=z['n'], stations=z['stations'], Q_Z_mdeg=(z['Q'] * MD).tolist(), c_Z_mm=(z['c'] * 1e3).tolist(),
                 boresight_head=bore.tolist(), start=z['start'])
        if QL is not None:
            d['Z_from_NL_rotvec_mdeg'] = (Rot.from_matrix(RQ @ QL.T).as_rotvec() * MD).tolist()
            bL = QL.T @ np.array([0.0, 0.0, 1.0])
            d['boresight_angle_to_NL_deg'] = float(np.degrees(np.arccos(np.clip(bore @ bL, -1, 1))))
            d['c_Z_minus_c_L_mm'] = ((z['c'] - chain['c']['L']) * 1e3).tolist()
            d['y_Z_mm'] = float((chain['h'][1] + z['c'][1]) * 1e3)      # h_y + c_Z,y: the identified lateral offset (as y_L)
        r = [(f([np.array(x) for x in arrs]), sg) for f, arrs, t, kind, zz, sg in ZCHAIN_FUNS if zz == zm and kind == 'rot']
        q = [(f([np.array(x) for x in arrs]), sg) for f, arrs, t, kind, zz, sg in ZCHAIN_FUNS if zz == zm and kind == 'pos']
        if r:
            d['chain_rot_rms_mdeg'] = float(np.sqrt(np.mean([np.sum((v * sg) ** 2) for v, sg in r])))
        if q:
            d['chain_pos_rms_mm'] = float(np.sqrt(np.mean([np.sum((v * sg) ** 2) for v, sg in q])))
        out['zoom'][str(zm)] = d
    rigs = {}
    for k, arr in rigblk.items():
        if str(rigkey[k]).startswith('ZR') and k[1] >= 10_000_000:
            rigs.setdefault(zoom_of(rigkey[k]), {})[id(arr)] = arr
    for zm, arrs in rigs.items():
        b = np.array([np.linalg.norm(x[4:7]) * 1e3 for x in arrs.values()])
        rv = np.array([Rot.from_quat(x[:4] / np.linalg.norm(x[:4])).as_rotvec() * MD for x in arrs.values()])
        C = np.array([-qR(x).T @ x[4:7] * 1e3 for x in arrs.values()])
        d = out['zoom'].setdefault(str(zm), {})
        d['rig'] = dict(n=len(arrs), baseline_mm=float(b.mean()), rotvec_mdeg=rv.mean(0).tolist(), C_ZR_in_ZL_mm=C.mean(0).tolist())
        if len(arrs) > 1:
            d['rig'].update(baseline_sd_mm=float(b.std(ddof=1)), baseline_se_mm=float(b.std(ddof=1) / np.sqrt(len(b))),
                            rotvec_sd_mdeg=rv.std(0, ddof=1).tolist(), C_sd_mm=C.std(0, ddof=1).tolist())
    # the deck targets and VF marks in the Z frames (Mastcam-Z px), and in the other frames of the Z stations
    # (Navcam / Hazcam: full-resolution 5120 x 3840 px)
    zimg = {(s['tag'], iid) for s in S for iid, im in s['images'].items() if str(s['cams'][im['camera']]['key']).startswith('Z')}
    ztags = {t for t, _ in zimg}
    out['deck_Z_targets'] = sorted({o['target'] for s in S for o in s['deck'] if (s['tag'], o['image']) in zimg})
    for kind in ('deck', 'vf_station'):
        if not OBS.get(kind):
            continue
        obs_k = [o[:5] for o in OBS[kind]]
        OBS['_z'] = obs_k
        try:
            e, _ = proj_res(S, ctx['pose'], rigblk, ctx['cam'], '_z')
        finally:
            OBS.pop('_z', None)
        sel = np.array([(o[0], o[1]) in zimg for o in obs_k])
        oth = np.array([(o[0] in ztags) and not z_ for o, z_ in zip(obs_k, sel)])
        if sel.any():
            ez = e[sel]; ok = np.isfinite(ez).all(1)
            out[f'{kind}_Z_rms_px'] = float(np.sqrt(np.mean((ez[ok] ** 2).sum(1)))) if ok.any() else None
            out[f'{kind}_Z_n'] = int(sel.sum())
        if oth.any():
            sc = np.array([o[4] for o in obs_k])[oth]
            en = e[oth] / sc[:, None]; ok = np.isfinite(en).all(1)
            out[f'{kind}_ecam_rms_fullres_px'] = float(np.sqrt(np.mean((en[ok] ** 2).sum(1)))) if ok.any() else None
            out[f'{kind}_ecam_n'] = int(oth.sum())
    out['pairs'] = [dict(tag=t, frame=int(f), **v) for (t, f), v in ZPAIRS.items()]
    return out


OBS = {}
FEAT_OF, FEAT_X, FEAT_OBS = {}, {}, {}
CHAIN_FUNS = {'chain_rot': [], 'chain_pos': []}
CAM0 = {}
POSES = {}
GT = np.zeros(3, dtype=np.float64)          # position-model rotation: azimuth-axis tilt (x, y) and azimuth zero (z)
GR = lambda v: Rot.from_rotvec(v).as_matrix()
KS = np.zeros(2, dtype=np.float64)          # chain resolver-angle scales (k_az, k_el): angle_used = angle (1 + k)
QT = {'L': np.zeros(3, dtype=np.float64), 'R': np.zeros(3, dtype=np.float64)}   # camera-frame pointing rate per eye, rad/C
T0Q = -20.0
SURVEY_SIG = {}
FRT = {}                                     # (tag, fid) -> camera temperature of the frame


def Mrot(Qv, Wv, az, el, ks, qt, T):
    """chain rotation cam <- RNAV"""
    dT = 0.0 if T is None else (T - T0Q)
    return GR(qt * dT) @ GR(Qv) @ Ry(el * (1 + ks[1])).T @ Rz(az * (1 + ks[0])).T @ GR(Wv)


def Mpos(Pxy, h, ce, G, az, el, ks):
    """chain camera centre in RNAV"""
    return np.r_[Pxy, 0] + GR(G) @ Rz(az * (1 + ks[0])) @ (h + Ry(-el * (1 + ks[1])) @ ce)
CL_OF, CL_T, CL_MEMBERS = {}, {}, {}
BAR_PTS = []
S_by_tag = {}
CHAIN_FID = []


def proj_res(S, pose, rigblk, cam, kind):
    """(n, 2) pixel residuals in native px, and station tags, of OBS[kind] at the current parameters."""
    by = {s['tag']: s for s in S}
    from collections import defaultdict
    grp = defaultdict(list)
    for i, (t, iid, X, uv, sc) in enumerate(OBS[kind]):
        grp[(t, iid)].append(i)
    out = np.zeros((len(OBS[kind]), 2)); tags = [None] * len(OBS[kind])
    for (t, iid), idx in grp.items():
        s = by[t]; im = s['images'][iid]; fr = s['frames'][im['frame']]; rig = s['rigs'][fr['rig']]
        p = pose[(t, im['frame'])]
        R, tt = qR(p), p[4:7]
        if im['camera'] != rig['ref']:
            rb = rigblk[(t, fr['rig'], im['camera'])]
            R, tt = qR(rb) @ R, qR(rb) @ tt + rb[4:7]
        c = s['cams'][im['camera']]
        pj = F.Projector(c['model'].name, cam[(t, im['camera'])], c['width'], c['height'])
        X = np.array([OBS[kind][i][2] for i in idx]); uv = np.array([OBS[kind][i][3] for i in idx])
        out[idx] = (pj((R @ X.T).T + tt) - uv) * im['scale']
        for i in idx:
            tags[i] = t
    return out, np.array(tags)


def rms_px(prob, blocks, sig):
    if not blocks:
        return None, 0.0
    o = pyceres.EvaluateOptions(); o.set_residual_blocks(blocks); o.apply_loss_function = False
    r = np.asarray(prob.evaluate_residuals(o), float)
    o2 = pyceres.EvaluateOptions(); o2.set_residual_blocks(blocks); o2.apply_loss_function = True
    r2 = np.asarray(prob.evaluate_residuals(o2), float)
    return float(np.sqrt(np.mean(r ** 2) * 2) * sig), float(0.5 * np.sum(r ** 2))


def cauchy(s2, c=2.0): return c * c * np.log1p(s2 / (c * c))
def huber(s2, c=3.0): return np.where(s2 <= c * c, s2, 2 * c * np.sqrt(s2) - c * c)


def report(a, S, prob, groups, gstation, rigblk, rigkey, nav_keys, Xd, Tg, P, chain, summ, ctx):
    out = {'args': vars(a), 'stations': [s['tag'] for s in S]}
    # 17 Nov: the Navcam form of the run - rig_T: the law's pp(T) out of the cameras, the station rigs and qT carry it
    if NAVLAW:                                    # 1 Dec 2026: what --nav-law did
        out['nav_law'] = {'dir': NAVLAW['dir'], 'replaced': sum(1 for r in NAVLAW_LOG if '->' in r[2]),
                          'kept': [list(r) for r in NAVLAW_LOG if '->' not in r[2]], 'sample': [list(r) for r in NAVLAW_LOG[:20]]}
    out['nav_form'] = {'form': 'rig_T' if getattr(a, 'nav_pp_T', 'law') == 'off' else 'pp_T',
                       'law_pp_slopes_px_per_C': ({e: list(PPT[e]) for e in 'LR'} if PPT else None),
                       'T0_degC': PPT.get('T0'), 'station_cameras_shifted': len(PPT_APPLIED),
                       'station_cameras_with_own_slopes': int(PPT_SOURCES.get('own', 0)),
                       'station_slopes_fallback': ({'folder': PPT_SOURCES['station'].get('folder'),
                                                    **{e: list(PPT_SOURCES['station'][e]) for e in 'LR'}}
                                                   if PPT_SOURCES.get('station') else None),
                       'largest_shift_px': (max((float(np.hypot(x[3], x[4])) for x in PPT_APPLIED), default=0.0))}
    cost, rms, by = {}, {}, {}
    for kind, sig, rho in (('tie', SIG_TIE_PX, cauchy), ('deck', SIG_DECK_PX, huber)):
        e, tags = proj_res(S, ctx['pose'], rigblk, ctx['cam'], kind)
        bad = ~np.isfinite(e).all(1)
        rms[f'{kind}_nan'] = int(bad.sum())
        e, tags = e[~bad], tags[~bad]
        s2 = (e ** 2).sum(1) / sig ** 2
        cost[kind] = float(0.5 * rho(s2).sum())
        rms[kind] = float(np.sqrt(np.mean((e ** 2).sum(1))))
        by[kind] = {t: float(np.sqrt(np.mean((e[tags == t] ** 2).sum(1)))) for t in sorted(set(tags))}
        if kind == 'tie':
            by['tie_median'] = {t: float(np.median(np.linalg.norm(e[tags == t], axis=1))) for t in sorted(set(tags))}
    for g, fl in CHAIN_FUNS.items():
        if fl:
            r = np.array([f([np.array(x) for x in arrs]) for f, arrs, t, e in fl])
            cost[g] = float(0.5 * huber((r ** 2).sum(1)).sum())
            sg = a.chain_rot_mdeg if g == 'chain_rot' else a.chain_pos_mm
            rms[g] = float(np.sqrt(np.mean(r ** 2)) * sg)
            if g == 'chain_rot' and len(CHAIN_FID) == len(fl):
                by['chain_rot_frames'] = [dict(tag=str(fid[0]), frame=str(fid[1]), eye=x[3], mdeg=(r[i] * sg).tolist())
                                          for i, (x, fid) in enumerate(zip(fl, CHAIN_FID))]
            for eye in ('L', 'R'):
                sel = [i for i, x in enumerate(fl) if x[3] == eye]
                rms[f'{g}_{eye}'] = float(np.sqrt(np.mean(r[sel] ** 2)) * sg)
                by[f'{g}_{eye}'] = {t: float(np.sqrt(np.mean(r[[i for i in sel if fl[i][2] == t]] ** 2)) * sg)
                                    for t in sorted({x[2] for x in fl})}
    if FEAT_X:
        e, tags = proj_res(S, ctx['pose'], rigblk, ctx['cam'], 'tie')
        ids = {id(v): k for k, v in FEAT_X.items()}
        fr = {}
        for (t, iid, X, uv, sc), ee in zip(OBS['tie'], e):
            k = ids.get(id(X))
            if k is not None:
                fr.setdefault(k, []).append(np.hypot(*ee) if np.all(np.isfinite(ee)) else 99.0)
        out['deckfeat'] = {int(k): {'rms_px': float(np.sqrt(np.mean(np.square(v)))), 'max_px': float(np.max(v)), 'n': len(v),
                                    'stations': len({t for t, _ in FEAT_OBS[k]}), 'X_mm': (FEAT_X[k] * 1e3).tolist()} for k, v in fr.items()}
        allf = np.concatenate([v for v in fr.values()]) if fr else np.zeros(0)
        rms['deckfeat'] = float(np.sqrt(np.mean(np.square(allf)))) if len(allf) else None
    out['cost'] = cost
    out['rms_px'] = rms
    out['deck_rms_by_station'] = by['deck']
    out['by_station'] = by
    Rg = Rot.from_rotvec(Tg[:3])
    out['deck_points_minus_survey_mm'] = {k: ((Xd[k] - (Rg.apply(P[k]) + Tg[3:6])) * 1e3).round(3).tolist() for k in Xd}
    out['deck_datum'] = {'rot_mdeg': (Tg[:3] * MD).tolist(), 't_mm': (Tg[3:6] * 1e3).tolist()}
    nb = {}
    for s in S:
        t = s['tag']
        for (tt, rid, cid) in nav_keys:
            if tt != t:
                continue
            arr = rigblk[(tt, rid, cid)]
            Ts = [im['T'] for im in s['images'].values() if im['camera'] == cid and im['T'] is not None
                  and s['frames'][im['frame']]['rig'] == rid]
            ndeck = sum(1 for o in s['deck'] if s['frames'][s['images'][o['image']]['frame']]['rig'] == rid)
            names = {o['target'] for o in s['deck'] if s['frames'][s['images'][o['image']]['frame']]['rig'] == rid}
            if not Ts:
                continue                          # a rig with no images in the block
            b = float(np.linalg.norm(arr[4:7]) * 1e3)
            nb[f"{t}/{rigkey[(tt, rid, cid)]}" + ("/cold" if rid >= 1000 else "")] = dict(baseline_mm=b, ppm=1e6 * (b / B0 - 1), T=float(np.median(Ts)) if Ts else None,
                                                     deck_obs=ndeck, front=len(names & {'TDF1', 'TDF2', 'TDF3', 'TDF4'}),
                                                     rear=len(names & {'AFT1', 'RPFA1', 'RPFA2'}),
                                                     rig_rotvec_mdeg=(Rot.from_quat(arr[:4] / np.linalg.norm(arr[:4])).as_rotvec() * MD).tolist(),
                                                     t_mm=(arr[4:7] * 1e3).tolist(), C_R_in_L_mm=(-qR(arr).T @ arr[4:7] * 1e3).tolist(),
                                                     sol_median=float(np.median([im['sol'] for im in s['images'].values() if im['camera'] == cid])),
                                                     sols=s['sols'])
    out['nav_baselines'] = nb
    # front Hazcam rigs (FR <- FL) and FL frame poses per station (--fhaz-shared: one of each); 17 Nov: the rear Hazcams
    # (RR <- RL, RL frame poses) the same way
    for sens, refk, outk in (('FR', 'FL', 'fhaz_rigs'), ('RR', 'RL', 'rhaz_rigs')):
        fh = {}
        for (tt, rid, cid), arr in rigblk.items():
            if not str(rigkey[(tt, rid, cid)]).startswith(sens):
                continue
            s_ = S_by_tag.get(tt)
            ims = [im for im in s_['images'].values() if s_['frames'][im['frame']]['rig'] == rid] if s_ else []
            fl = [im for im in ims if str(s_['cams'][im['camera']]['key']).startswith(refk)]
            fp = POSES['pose'].get((tt, fl[0]['frame'])) if (fl and POSES.get('pose') is not None) else None
            Rf = qR(fp) if fp is not None else None
            fh[f'{tt}|{rid}'] = {'tag': tt, 'rig': [float(x) for x in arr], 'baseline_mm': float(np.linalg.norm(arr[4:7]) * 1e3),
                                 'rig_rotvec_mdeg': (Rot.from_quat(arr[:4] / np.linalg.norm(arr[:4])).as_rotvec() * MD).tolist(),
                                 f'{refk}_pose': None if fp is None else [float(x) for x in fp],
                                 f'{refk}_rotvec_mdeg': None if Rf is None else (Rot.from_matrix(Rf).as_rotvec() * MD).tolist(),
                                 f'C_{refk}_mm': None if Rf is None else (-Rf.T @ fp[4:7] * 1e3).tolist(),
                                 'sol': float(np.median([im['sol'] for im in ims])) if ims else None,
                                 'T': None if not ims else (float(np.median([im['T'] for im in ims if im.get('T') is not None]))
                                                            if any(im.get('T') is not None for im in ims) else None)}
        out[outk] = fh
    out['survey_sigma_mm'] = {k: [1e3 * x for x in v] for k, v in SURVEY_SIG.items()}
    if POSES.get('pose') is not None:            # frame poses (cam <- RNAV, as pycolmap arrays) and rig sensor poses, for later fits
        out['frame_poses'] = {f'{k[0]}|{k[1]}': [float(v) for v in arr] for k, arr in POSES['pose'].items() if k[0] != 'ARCH'}
        out['rig_poses'] = {'|'.join(map(str, k)): [float(v) for v in arr] for k, arr in POSES['rig'].items()}
    if CL_T:
        out['clusters'] = {}
        for c_, T_ in CL_T.items():
            Rc = Rot.from_rotvec(T_[:3]); sc = float(np.exp(T_[6])) if a.cluster_scale else 1.0
            out['clusters'][c_] = dict(rot_mdeg=(T_[:3] * MD).tolist(), t_mm=(T_[3:6] * 1e3).tolist(), scale_ppm=1e6 * (sc - 1),
                                       res_mm={k: ((Xd[k] - (sc * Rc.apply(P[k]) + T_[3:6])) * 1e3).round(3).tolist() for k in CL_MEMBERS[c_] if k in Xd})
    if BAR_PTS:
        d_ = np.array([(np.linalg.norm(X['LDIFF'] - X['RDIFF']) - L0) * 1e3 for _, X, L0 in BAR_PTS])
        out['bar'] = dict(pairs=len(BAR_PTS), length_minus_survey_mm=dict(mean=float(d_.mean()), sd=float(d_.std()), rms=float(np.sqrt(np.mean(d_ ** 2)))),
                          per_pair_mm={st: float(v) for (st, _, _), v in zip(BAR_PTS, d_)})
    if CAM0:
        out['cam_fxfy'] = {f"{k[0]}/{v[0]}": dict(dfx_ppm=float(1e6 * (v[2][0] / v[1][0] - 1)), dfy_ppm=float(1e6 * (v[2][1] / v[1][1] - 1)),
                                                  aspect_ppm=float(1e6 * ((v[2][1] / v[2][0]) / (v[1][1] / v[1][0]) - 1)))
                           for k, v in CAM0.items()}
    if chain:
        ch = {'W_mdeg': (chain['W'] * MD).tolist(), 'P_xy_mm': (chain['P'] * 1e3).tolist(),
              'P_minus_label_axis_mm': (chain['P'] * 1e3 - np.array([804.97, 559.44])).tolist(),
              'h_mm': (chain['h'] * 1e3).tolist(), 'c_L_mm': (chain['c']['L'] * 1e3).tolist(), 'c_R_mm': (chain['c']['R'] * 1e3).tolist(),
              'y_L_mm': float((chain['h'][1] + chain['c']['L'][1]) * 1e3), 'y_R_mm': float((chain['h'][1] + chain['c']['R'][1]) * 1e3)}
        ch['G_pos_mdeg'] = (GT * MD).tolist()
        ch['angle_scale_ppm'] = {'az': float(KS[0] * 1e6), 'el': float(KS[1] * 1e6)}
        ch['qT_mdeg_per_C'] = {e_: (QT[e_] * MD).tolist() for e_ in 'LR'}
        for e in ('L', 'R'):
            ch[f'Q_{e}_mdeg'] = {t: (q * MD).tolist() for t, q in chain['Q'][e].items()}
        out['chain'] = ch
    if summ is not None:
        out['solver'] = {'brief': summ.BriefReport(), 'initial_cost': summ.initial_cost, 'final_cost': summ.final_cost,
                         'iterations': summ.num_successful_steps + summ.num_unsuccessful_steps}
    return out


if __name__ == '__main__':
    main()
