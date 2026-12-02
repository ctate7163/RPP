import sys, importlib.util, numpy as np
sys.path.insert(0, "/home/claude/deck_e0/stub"); sys.path.insert(0, "/home/claude/rpp/src")
spec = importlib.util.spec_from_file_location("jb", "/home/claude/deck_e0/joint_ba_e0.py"); jb = importlib.util.module_from_spec(spec)
import os; _d = os.path.dirname
spec.loader.exec_module(jb)
import pyceres, pycolmap, json
import pycolmap.cost_functions as cf
from scipy.spatial.transform import Rotation as Rot
cm = json.load(open("/home/claude/rpp/src/rpp/data/cmods/M2020_NL_fisheye_tangential.json"))
name, params = cm["model"], np.ascontiguousarray(cm["params"], float)
print(name, len(params))
model = pycolmap.CameraModelId.__members__[name]
rng = np.random.default_rng(0)
def blocks():
    X = np.ascontiguousarray([0.5, -0.4, 1.4]) 
    q = Rot.from_rotvec([0.1, -0.2, 0.05]).as_quat(); pose = np.ascontiguousarray(np.r_[q, 0.02, 0.01, 0.03])
    q2 = Rot.from_rotvec([0.01, 0.02, -0.01]).as_quat(); rig = np.ascontiguousarray(np.r_[q2, -0.424, 0.0, 0.001])
    return X, rig, pose, params.copy()
cov = np.eye(2) * 0.35 ** 2
for kind in ("", "Rig"):
    X, rig, pose, cp = blocks()
    bl = [X, rig, pose, cp] if kind else [X, pose, cp]
    uv = np.array([2400.0, 1700.0])
    # plain
    p0 = pyceres.Problem(); c0 = getattr(cf, kind + "ReprojErrorCost")(model, cov, uv); rb0 = p0.add_residual_block(c0, None, bl)
    r0 = np.asarray(c0.evaluate(*bl)[0]).ravel()
    jb.S_by_tag.clear(); jb.E0[:] = 0
    jb.E0CTX.update(mode="free", near=3.0, cam={("ARCH", "x"): cp}, nav_ids=None, n=0, n_far=0, proj={})
    p1 = pyceres.Problem(); rb1 = jb._reproj(p1, kind, model, cov, uv, None, bl)
    pc = jb.KEEP[-1]
    r1 = pc.fun([np.asarray(b_, float) for b_ in bl] + [np.zeros(1)])
    r2 = pc.fun([np.asarray(b_, float) for b_ in bl] + [np.array([0.005])])
    print(kind or "plain", "pycolmap", r0, "pupil cost at 0", r1, "n", jb.E0CTX["n"], "max diff", np.abs(r0 - r1).max())
    print("   e0 = 5 mm moves the image by (px)", (r2 - r1) * 0.35)
# ---- a synthetic deck: 3 station frames (NL ref + NR on a rig), 30 near points, truth e0 = 4 mm; solve with e0 free
jb.KEEP.clear()
truth = 0.004
def proj(Xc, e0):
    return jb.F.Projector(name, list(params), 5120, 3840)(jb.pupil_point(Xc, e0)[None])[0]
rig_t = np.r_[Rot.from_rotvec([0.0, 0.01, 0.0]).as_quat(), -0.424, 0.0, 0.0]
pts = np.c_[rng.uniform(-1.0, 1.0, 40), rng.uniform(-0.8, 0.8, 40), rng.uniform(1.0, 2.0, 40)]
poses = [np.r_[Rot.from_rotvec(w).as_quat(), t] for w, t in (([0, 0, 0], [0, 0, 0]), ([0.0, 0.35, 0.0], [0.3, 0.0, 0.1]), ([0.2, -0.3, 0.05], [-0.2, 0.1, 0.0]))]
jb.E0[:] = 0.0
cpb = params.copy()
jb.E0CTX.update(mode="free", near=3.0, cam={("ARCH", "x"): cpb}, nav_ids=None, n=0, n_far=0, proj={})
prob = pyceres.Problem()
Xb = [np.ascontiguousarray(x + (rng.normal(0, 0.002, 3) if i >= 6 else 0.0)) for i, x in enumerate(pts)]
pb = [np.ascontiguousarray(p_.copy()) for p_ in poses]; rb_ = np.ascontiguousarray(rig_t.copy())
nobs = 0
for p_true, p_blk in zip(poses, pb):
    R, t = jb.qR(p_true), p_true[4:7]
    for X_true, X_blk in zip(pts, Xb):
        for rigged in (False, True):
            Rc, tc = (jb.qR(rig_t) @ R, jb.qR(rig_t) @ t + rig_t[4:7]) if rigged else (R, t)
            Xc = Rc @ X_true + tc
            if Xc[2] < 0.3: continue
            uv = proj(Xc, truth) + rng.normal(0, 0.1, 2)
            if not (0 < uv[0] < 5120 and 0 < uv[1] < 3840): continue
            bl = [X_blk, rb_, p_blk, cpb] if rigged else [X_blk, p_blk, cpb]
            jb._reproj(prob, "Rig" if rigged else "", model, np.eye(2) * 0.1 ** 2, uv, None, bl); nobs += 1
prob.set_parameter_block_constant(cpb); prob.set_parameter_block_constant(pb[0]); prob.set_parameter_block_constant(rb_)
for X_blk in Xb[:6]:
    prob.set_parameter_block_constant(X_blk)      # six surveyed targets
for p_ in pb[1:]:
    prob.add_residual_block(jb.keep(jb.UnitQ()), None, [p_])
opt = pyceres.SolverOptions(); opt.max_num_iterations = 200; opt.function_tolerance = 1e-14; opt.gradient_tolerance = 1e-14; opt.parameter_tolerance = 1e-12; opt.minimizer_progress_to_stdout = False
summ = pyceres.SolverSummary(); pyceres.solve(opt, prob, summ)
sd = None
try:
    cv = pyceres.Covariance(pyceres.CovarianceOptions())
    if cv.compute([(jb.E0, jb.E0)], prob):
        sd = float(np.sqrt(np.asarray(cv.get_covariance_block(jb.E0, jb.E0), float).ravel()[0]))
except Exception as e:
    print("cov:", type(e).__name__, e)
print(f"synthetic: {nobs} observations, e0 fitted {jb.E0[0]*1e3:.2f} mm (truth {truth*1e3:.1f}), sd {None if sd is None else round(sd*1e3, 2)} mm; {summ.BriefReport()}")
