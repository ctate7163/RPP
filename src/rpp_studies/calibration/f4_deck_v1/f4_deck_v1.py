"""Freeze 4, steps 1 and 2 (18 Dec 2026; RPP 1.1.5).

Christian, 18 Dec 11:16: "do 1 and 2. Don't mask the deck images. start the first parts of f4"
  1. Realign the deck 360 stations and detect the fiducials.
  2. Deck joint D1: rig rotation, baseline and principal points in one adjustment, with the targets self-surveyed
     (AFT1 at about 1.5 mm).

What this is.  The deck joint of pf3 ran on station blocks aligned on 13-17 Nov with MPPP 0.95.5 and the camera
models of that time (D:\\rover_frame_eod_early; pf3 only moved their Navcam cameras onto its law, "no station
realignment").  This driver aligns the same stations again with RPP 1.1.5 and the pf3 models, and then runs the same
joint adjustment on the new blocks.  The November deck package (station.py, vf_station.py, deckpts.py, deckfeat.py,
joint_load.py, joint_ba.py, eod_report.py, all_report.py, deck_joint_model.py: byte copies in pkg\\) does the work;
its ``mppp.*`` imports are forwarded to RPP's modules by shim\\src\\mppp.  Nothing of D:\\rover_frame_eod_early or of
the package in Claude outputs\\old is read or written.

    python f4_deck_v1.py stations --part K --of N     step 1 for the stations i with i % N == K - 1 (sol order)
    python f4_deck_v1.py joint                         step 2: joint data, pilot, drop list, D1, reports
    python f4_deck_v1.py jackknife                     D1 five times with a fifth of the stations left out, reports again
    python f4_deck_v1.py status

Step 1, per station (as eod_pc.one_station):
  * its listed products (f4_deck_frames.json: the end-of-drive Navcam 360, the front Hazcam pair and the rear Hazcam
    pair nearest in time) are hard-linked from the archive into <work>\\pds\\<ST>; a Navcam product that is not a
    full frame of the listed resolution is skipped;
  * ``python -m rpp run a1e_<st>`` with settings_f4_deck.json: no mask inference (the deck is the subject), the deck
    targets in the station's adjustment, 16k SIFT features from octave -1, Navcam intrinsics held at the pf3 law,
    the Navcam rig free; half brightness (brightness_factor 0.5, as the rover-deck block: the deck saturates at the
    terrain's level); the fiducial centers by the least-squares sub-pixel fit (RPP_FIDUCIAL_REFINE=lsq);
  * station.py (the baseline at the survey's scale, the frames in the rover frame) and vf_station.py (the
    vicarious fiducials in the station's Navcam frames; the station's older lines in vfst.jsonl are removed first);
  * the block's images, masks, databases and the intermediate models are deleted (sparse\\cahv_ba and
    sparse\\cahv_ba_deck, the logs and the health files stay).
A finished station is skipped when the step runs again.  The part stops early when its first three stations all fail.

Step 2 (as eod_pc.joint_data / joints, pf3.deck_joint):
  * deckpts.py, deckfeat.py 1.2 3, joint_load.py -> joint_data.pkl, deckfeat.pkl
  * D1_pilot, then the deck features over 1 px rms dropped, then D1: joint_ba.py with pf3's options and
    --target-sigma-scale AFT1=10 (the survey as a prior, 0.15 / 0.15 / 0.30 mm; AFT1 1.5 / 1.5 / 3.0 mm; TDF4 free),
    the Navcam cameras from the pf3 law (--nav-law), one free Navcam rig (rotation and translation) per station
  * eod_report.py, all_report.py, deck_joint_model.py export
Not in D1 (not built; see the status file): the principal points as free parameters of the joint, the mast-head
thermal term beyond the chain's qT.

Exit code: 0 the step ran and its own checks passed; 1 it ran and something failed; 2 it could not run.  The status
file has the words.
"""
import argparse
import json
import os
import shutil
import subprocess
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor

HERE = os.path.dirname(os.path.abspath(__file__))
PKG = os.path.join(HERE, 'pkg')
SHIM = os.path.join(HERE, 'shim')
PY = sys.executable
LOCK = threading.Lock()

DECK_ARGS = ['--free-sep', '--navrig', 'station', '--rigrot', 'full', '--chain', 'both', '--tdf4-free', '--fhaz-shared',
             '--rhaz-shared', '--chain-pos-tilt', '--survey-sigma-mm', '0.15,0.15,0.3', '--target-sigma-scale', 'AFT1=10',
             '--chain-angle-scale', 'el', '--chain-qT', '--chain-angles', 'resolver', '--nav-pp-T', 'off']     # pf3's, AFT1 x10
CHAIN_EXCLUDE = 'S067D0000'                         # pf3's default
CLEAN = (('processed', 'images_png8'), ('processed', 'masks'), ('colmap', 'images'), ('colmap', 'masks'), ('colmap', 'gui_native'),
         ('colmap', 'error_input'), ('colmap', 'error_input_navcam'), ('colmap', 'sparse', '_triangulation'),
         ('colmap', 'sparse', 'cahv_ba_navcam'), ('colmap', 'sparse', 'cahv_ba_single'), ('colmap', 'sparse', 'cahv_initial'))
# (the joint reads sparse\\cahv_ba_deck only; cahv_ba stays beside it: about 20 MB a station instead of 45)


def now():
    return time.strftime('%Y-%m-%d %H:%M:%S')


def log(a, msg, status=False):
    line = f"{now()} {msg}"
    print(line, flush=True)
    with LOCK:
        with open(os.path.join(a.work, 'f4_deck.log'), 'a', encoding='utf-8') as f:
            f.write(line + '\n')
        if status and a.status:
            with open(a.status, 'a', encoding='utf-8') as f:
                f.write(line + '\n')


def base_env(a, extra=None):
    e = dict(os.environ)
    src = os.path.join(a.rpp, 'src')
    e['PYTHONPATH'] = src                              # this run's checkout only (the shim adds itself)
    e['RPP_HOME'] = a.rpp
    e['RPP_CMODS'] = a.cmods
    e['RPP_NOPAUSE'] = '1'
    e['RPP_FIDUCIAL_REFINE'] = 'lsq'
    e['KMP_DUPLICATE_LIB_OK'] = 'TRUE'
    e.setdefault('RPP_THREADS', str(a.threads))
    e['EOD_WORK'] = a.work                             # the package's names (eodcfg.py)
    e['MPPP_HOME'] = SHIM
    e['NAVJOINT'] = a.cmods
    for k in ('MPPP_CMODS', 'MPPP_PDS', 'MPPP_SCAPES', 'MPPP_THREADS', 'A1_SET', 'A1_SUFFIX', 'A1_TWIN', 'EOD_NAV_FORM',
              'EOD_STATIONS', 'RPP_PDS', 'RPP_SCAPES'):
        e.pop(k, None)
    if extra:
        e.update(extra)
    return e


def run(a, cmd, logname, extra=None, timeout=None, cwd=None):
    os.makedirs(os.path.join(a.work, 'logs'), exist_ok=True)
    with open(os.path.join(a.work, 'logs', logname), 'w', encoding='utf-8', errors='replace') as f:
        f.write(f"# {now()} {subprocess.list2cmdline([str(c) for c in cmd])}\n")
        f.flush()
        try:
            p = subprocess.run([str(c) for c in cmd], stdout=f, stderr=subprocess.STDOUT, env=base_env(a, extra), timeout=timeout, cwd=cwd)
        except subprocess.TimeoutExpired:
            f.write(f"\n# {now()} timed out after {timeout} s\n")
            return 124
    return p.returncode


def dims(path):
    out = subprocess.run([PY, os.path.join(PKG, 'imgdims.py'), path], capture_output=True, text=True)
    return out.stdout.strip()


def load_frames(a):
    d = json.load(open(a.frames, encoding='utf-8'))
    order = sorted(d['stations'], key=lambda s: (d['stations'][s]['sol'], s))
    return d['stations'], order


def write_sites(a, frames, order):
    """The site definitions of the stations: one single-sol site a1e_<st> each (the form of eod_pc.sites_all)."""
    sites = {}
    for st in order:
        c = frames[st]
        sites['a1e_' + st.lower()] = {
            "sols": [[c['sol'], c['sol']]], "label": f"f4 deck station {st} sol {c['sol']}", "official_blocks": [],
            "max_waypoint_separation_m": 0.0, "n_waypoints": 1, "rover_sites": [int(st[1:4])], "zcam": [],
            "no_mask_inference_at": [], "settings": {}, "n_primary": 1, "n_nearby": 0,
            "notes": f"freeze 4 step 1 (18 Dec 2026): the end-of-drive Navcam 360 and Hazcam pairs of {st}, "
                     f"{c.get('res', 'medium')}-res, no mask inference"}
    out = os.path.join(a.work, 'sites_f4_deck.json')
    json.dump({"_about": "freeze 4 deck stations (f4_deck_v1.py)", "version": 5, "sites": sites, "official_blocks": {}, "groups": {}},
              open(out, 'w', encoding='utf-8'), indent=1)
    return out


def drop_vf_lines(a, st):
    """A station's older lines out of vfst.jsonl (a station run again after a stop must not be in it twice)."""
    f = os.path.join(a.work, 'vfst.jsonl')
    if not os.path.exists(f):
        return 0
    with LOCK:
        lines = open(f, encoding='utf-8').read().splitlines()
        keep = [l for l in lines if l.strip() and json.loads(l).get('tag') != st]
        if len(keep) != len(lines):
            tmp = f + '.tmp'
            open(tmp, 'w', encoding='utf-8').write(''.join(l + '\n' for l in keep))
            os.replace(tmp, f)
        return len(lines) - len(keep)


def one_station(st, c, a, sites, stop):
    work = a.work
    done = os.path.join(work, 'done', st)
    if os.path.exists(done):
        return st, 'skipped'
    if stop.is_set():
        return st, 'not run'
    pds = os.path.join(work, 'pds', st)
    shutil.rmtree(pds, ignore_errors=True)
    n, missing = 0, 0
    for name in c['L'] + c['R'] + c['fh'] + list(c.get('rh') or []):
        sub = {'F': 'fcam', 'R': 'rcam'}.get(name[0], 'ncam')
        sol = f"{int(name[4:8]):05d}"
        src = os.path.join(a.pds, 'datadrive', sol, 'ids', 'rdr', sub, name + '.IMG')
        if not os.path.exists(src):
            log(a, f"{st}: missing {src}")
            missing += 1
            continue
        want = ('3840x5120',) if c.get('res') == 'full' else ('1920x2560',)
        if name[0] == 'N' and dims(src) not in want:
            log(a, f"{st}: skip {name} (not a {'full-res' if c.get('res') == 'full' else 'medium-res'} full frame)")
            continue
        d = os.path.join(pds, 'datadrive', sol, 'ids', 'rdr', sub)
        os.makedirs(d, exist_ok=True)
        try:
            os.link(src, os.path.join(d, name + '.IMG'))
        except OSError:
            shutil.copy2(src, os.path.join(d, name + '.IMG'))
        n += 1
    log(a, f"{st}: {n} products" + (f" ({missing} missing in the archive)" if missing else ''))
    name = 'a1e_' + st.lower()
    scapes = os.path.join(work, 'scapes')
    os.makedirs(scapes, exist_ok=True)
    for x in os.listdir(scapes):                       # a block left by a stopped run: made again from nothing
        if x.endswith('_' + name):
            shutil.rmtree(os.path.join(scapes, x), ignore_errors=True)
    t0 = time.time()
    rc = run(a, [PY, '-m', 'rpp', 'run', name, '--sites-file', sites, '--settings', a.settings, '--force'], f'log_{st}.txt',
             extra={'RPP_PDS': pds, 'RPP_SCAPES': scapes}, timeout=4 * 3600, cwd=a.rpp)
    wk = [os.path.join(scapes, x) for x in os.listdir(scapes) if x.endswith('_' + name)]
    deck = os.path.join(wk[0], 'colmap', 'deck', 'deck_cahv_ba_deck.json') if wk else ''
    if rc != 0 or not wk:
        log(a, f"{st}: rpp run failed (exit {rc}); see logs\\log_{st}.txt")
        shutil.rmtree(pds, ignore_errors=True)
        return st, 'failed'
    wk = wk[0]
    stj = os.path.join(work, f'st_{st}.json')
    if os.path.exists(stj):
        os.remove(stj)
    rc1 = run(a, [PY, os.path.join(PKG, 'station.py'), wk, pds, stj], f'station_{st}.txt') if os.path.exists(deck) else -2
    rc2 = -1
    if rc1 == 0:
        drop_vf_lines(a, st)
        rc2 = run(a, [PY, os.path.join(PKG, 'vf_station.py'), stj, pds], f'vfst_{st}.txt')
    for sub in CLEAN:
        shutil.rmtree(os.path.join(wk, *sub), ignore_errors=True)
    for f in ('database.db', 'features.db'):
        try:
            os.remove(os.path.join(wk, 'colmap', f))
        except OSError:
            pass
    shutil.rmtree(pds, ignore_errors=True)
    if rc1 != 0:
        log(a, f"{st}: " + ("no deck fit (no colmap\\deck\\deck_cahv_ba_deck.json)" if rc1 == -2 else f"station.py failed (exit {rc1})"))
        return st, 'failed'
    os.makedirs(os.path.dirname(done), exist_ok=True)
    open(done, 'w').write(now())
    s = json.load(open(stj, encoding='utf-8'))
    dk = s.get('deck') or {}
    try:
        log(a, f"{st}: done in {(time.time() - t0) / 60:.1f} min - deck {dk.get('observations')} targets in {dk.get('images')} images, "
               f"rms {float(dk.get('rms_px') or 'nan'):.2f} px, Navcam baseline {float(s.get('navcam_baseline_mm') or 'nan'):.3f} mm (vf_station exit {rc2})")
    except (TypeError, ValueError):
        log(a, f"{st}: done (vf_station exit {rc2})")
    return st, 'done'


def table(a, frames, order):
    """step1_stations.csv: what each finished station gave, next to November's block of the same station when
    --old-work can be read."""
    rows = []
    for st in order:
        f = os.path.join(a.work, f'st_{st}.json')
        if not os.path.exists(f):
            rows.append([st, frames[st]['sol'], 'no'] + [''] * 9)
            continue
        s = json.load(open(f, encoding='utf-8'))
        dk = s.get('deck') or {}
        o, od = {}, {}
        fo = os.path.join(a.old_work, f'st_{st}.json') if a.old_work else ''
        if fo and os.path.exists(fo):
            try:
                o = json.load(open(fo, encoding='utf-8'))
                od = o.get('deck') or {}
            except (OSError, ValueError):
                pass
        b, bo = s.get('navcam_baseline_mm'), o.get('navcam_baseline_mm')
        rows.append([st, frames[st]['sol'], 'yes', s.get('n_frames'), s.get('T_degC'), dk.get('observations'), dk.get('images'),
                     dk.get('rms_px'), b, od.get('observations'), od.get('rms_px'), bo,
                     (1e6 * (b - bo) / bo) if (b and bo) else ''])
    out = os.path.join(a.work, 'step1_stations.csv')
    with open(out, 'w', encoding='utf-8', newline='') as f:
        f.write('station,sol,done,navcam_frames,T_degC,deck_targets,deck_images,deck_rms_px,navcam_baseline_mm,'
                'nov_deck_targets,nov_deck_rms_px,nov_navcam_baseline_mm,baseline_change_ppm\n')
        for r in rows:
            f.write(','.join('' if v is None else (f'{v:.4f}' if isinstance(v, float) else str(v)) for v in r) + '\n')
    return out, rows


def med(v):
    v = sorted(x for x in v if isinstance(x, (int, float)))
    return v[len(v) // 2] if v else float('nan')


def stations(a):
    frames, order = load_frames(a)
    sites = write_sites(a, frames, order)
    todo = [s for i, s in enumerate(order) if i % a.of == a.part - 1]
    log(a, f"step 1 part {a.part} of {a.of}: {len(todo)} of {len(order)} stations, {a.parallel} at a time, RPP {a.rpp}, models {a.cmods}", status=True)
    stop = threading.Event()
    res = []

    def one(st):
        try:
            r = one_station(st, frames[st], a, sites, stop)
        except Exception as e:                           # noqa: BLE001 - one station's fault does not end the part
            log(a, f"{st}: {type(e).__name__}: {e}")
            r = (st, 'failed')
        with LOCK:
            res.append(r)
            ran = [x for x in res if x[1] in ('done', 'failed')]
            if len(ran) >= 3 and all(x[1] == 'failed' for x in ran[:3]) and not stop.is_set():
                stop.set()
        return r

    with ThreadPoolExecutor(max_workers=a.parallel) as ex:
        list(ex.map(one, todo))
    n = {k: sum(1 for _, r in res if r == k) for k in ('done', 'skipped', 'failed', 'not run')}
    out, rows = table(a, frames, order)
    mine = [r for r in rows if r[0] in todo and r[2] == 'yes']
    fin = sum(1 for r in rows if r[2] == 'yes')
    log(a, f"step 1 part {a.part} of {a.of}: " + json.dumps(n) + (" - STOPPED EARLY: the first three stations all failed" if stop.is_set() else ''), status=True)
    if mine:
        log(a, f"  this part's stations: median deck targets {med([r[5] for r in mine])}, median deck rms {med([r[7] for r in mine]):.2f} px "
               f"(November {med([r[10] for r in mine]):.2f}), median Navcam baseline {med([r[8] for r in mine]):.3f} mm "
               f"(November {med([r[11] for r in mine]):.3f})", status=True)
    log(a, f"  finished stations in all: {fin} of {len(order)}; table {out}", status=True)
    failed = [s for s, r in res if r == 'failed']
    if failed:
        log(a, "  failed: " + ', '.join(failed), status=True)
    ok = (not stop.is_set()) and n['not run'] == 0 and (n['done'] + n['skipped']) >= 0.85 * len(todo)
    log(a, f"step 1 part {a.part} of {a.of}: " + ("OK" if ok else "FAILED (fewer than 85 % of its stations finished)"), status=True)
    return 0 if ok else 1


# ------------------------------------------------------------------------------------------------ step 2
def joint_ba(a, name, extra, drop=None):
    w = a.work
    out = os.path.join(w, f'jr_{name}.json')
    if os.path.exists(out) and not a.redo:
        log(a, f"joint {name}: already there ({out})")
        return out
    args = DECK_ARGS + ['--data', os.path.join(w, 'joint_data.pkl'), '--deckfeat', os.path.join(w, 'deckfeat.pkl'),
                        '--vf', os.path.join(PKG, 'vf_selected5.json'), '--vf-station', os.path.join(w, 'vfst.jsonl'),
                        '--label-index', a.label_index, '--chain-exclude', CHAIN_EXCLUDE, '--iters', str(a.iters),
                        '--nav-law', a.cmods, '--rpp-src', os.path.join(a.rpp, 'src'), '--out', out]
    if drop:
        args += ['--deckfeat-drop', drop]
    t0 = time.time()
    rc = run(a, [PY, os.path.join(PKG, 'joint_ba.py')] + args + list(extra), f'jr_{name}.log', timeout=a.joint_timeout_h * 3600)
    log(a, f"joint {name}: exit {rc} after {(time.time() - t0) / 60:.0f} min (logs\\jr_{name}.log)", status=True)
    return out if rc == 0 and os.path.exists(out) else None


def joint(a):
    frames, order = load_frames(a)
    fin = [s for s in order if os.path.exists(os.path.join(a.work, 'done', s)) and os.path.exists(os.path.join(a.work, f'st_{s}.json'))]
    log(a, f"step 2: deck joint D1 on {len(fin)} of {len(order)} stations", status=True)
    if len(fin) < a.min_stations:
        log(a, f"step 2: NOT RUN - fewer than {a.min_stations} finished stations (step 1 is not through)", status=True)
        return 2
    if not os.path.exists(a.label_index):
        log(a, f"step 2: NOT RUN - no label index {a.label_index}", status=True)
        return 2
    setf = os.path.join(a.work, 'set_f4.json')
    old = json.load(open(setf)) if os.path.exists(setf) else None
    data = [os.path.join(a.work, n) for n in ('joint_data.pkl', 'deckfeat.pkl')]
    if old != fin or not all(os.path.exists(f) for f in data) or a.redo:
        json.dump(fin, open(setf, 'w'))
        for f in data + [os.path.join(a.work, 'deckpts.pkl'), os.path.join(a.work, 'deckfeat_drop.json')]:
            if os.path.exists(f):
                os.remove(f)
        for n in os.listdir(a.work):                   # joints of another station set: kept under another name
            if n.startswith('jr_') and n.endswith('.json'):
                os.replace(os.path.join(a.work, n), os.path.join(a.work, n[:-5] + time.strftime('_before_%Y%m%d_%H%M%S.json')))
        ex = {'A1_SET': setf}
        for script, args, lg in (('deckpts.py', [], 'deckpts.log'), ('deckfeat.py', ['1.2', '3'], 'deckfeat.log'), ('joint_load.py', [], 'joint_load.log')):
            rc = run(a, [PY, os.path.join(PKG, script)] + args, lg, extra=ex, timeout=6 * 3600)
            if rc != 0:
                log(a, f"step 2: FAILED - {script} exit {rc} (logs\\{lg})", status=True)
                return 1
        log(a, "joint data written (joint_data.pkl, deckfeat.pkl)", status=True)
    drop = os.path.join(a.work, 'deckfeat_drop.json')
    if not os.path.exists(drop):
        p = joint_ba(a, 'D1_pilot', [])
        if not p:
            log(a, "step 2: FAILED - the pilot joint", status=True)
            return 1
        r = json.load(open(p))
        d = sorted(int(k) for k, v in (r.get('deckfeat') or {}).items() if v['rms_px'] > 1.0)
        json.dump(d, open(drop, 'w'))
        log(a, f"deck features dropped (> 1 px): {len(d)} of {len(r.get('deckfeat') or {})}", status=True)
    p = joint_ba(a, 'D1', [], drop)
    if not p:
        log(a, "step 2: FAILED - the joint D1", status=True)
        return 1
    return reports(a, p, setf)


def reports(a, p, setf):
    ex = {'A1_SET': setf}
    rcs = {}
    rcs['eod_report'] = run(a, [PY, os.path.join(PKG, 'eod_report.py'), a.work, 'D1'], 'eod_report_D1.log', extra=ex, timeout=2 * 3600)
    rcs['all_report'] = run(a, [PY, os.path.join(PKG, 'all_report.py'), p, os.path.join(a.work, 'all_rig')], 'all_report_D1.log', extra=ex, timeout=2 * 3600)
    rcs['mast_model'] = run(a, [PY, os.path.join(PKG, 'deck_joint_model.py'), 'export', p, os.path.join(a.work, 'eod_report.json'),
                                os.path.join(a.work, 'deck_joint_mast_model_D1.json')], 'deck_joint_model_D1.log', extra=ex, timeout=3600)
    r = json.load(open(p))
    rms = r.get('rms_px') or {}
    log(a, "D1 rms px: " + json.dumps({k: (round(v, 3) if isinstance(v, float) else v) for k, v in rms.items() if not k.endswith('_nan')}), status=True)
    for n in ('eod_report.txt', 'all_rig.txt'):
        f = os.path.join(a.work, n)
        if os.path.exists(f):
            for line in open(f, encoding='utf-8', errors='replace').read().splitlines():
                if any(k in line for k in ('Navcam baseline', 'baseline: mean', 'deck points minus survey', 'EOD joint')):
                    log(a, f"  {n}: {line.strip()[:400]}", status=True)
    bad = [k for k, v in rcs.items() if v != 0]
    log(a, f"{a.step}: " + ("OK - D1 written (" + p + ")" if not bad else f"D1 written, but the report step(s) {bad} failed (logs\\*_D1.log)"), status=True)
    return 0 if not bad else 1


def jackknife(a):
    """D1 with one fifth of the stations left out, five times (jr_D1_st0..4.json): the delete-group errors of every
    quantity of the reports, which are then written again with them."""
    p = os.path.join(a.work, 'jr_D1.json')
    drop = os.path.join(a.work, 'deckfeat_drop.json')
    setf = os.path.join(a.work, 'set_f4.json')
    if not all(os.path.exists(f) for f in (p, drop, setf)):
        log(a, "jackknife: NOT RUN - no D1 yet (jr_D1.json, deckfeat_drop.json, set_f4.json)", status=True)
        return 2
    bad = [k for k in range(5) if not joint_ba(a, f'D1_st{k}', ['--st-group-out', str(k)], drop)]
    if bad:
        log(a, f"jackknife: FAILED - the joints {bad}", status=True)
        return 1
    return reports(a, p, setf)


def status(a):
    frames, order = load_frames(a)
    fin = [s for s in order if os.path.exists(os.path.join(a.work, 'done', s))]
    print(f"{len(fin)} of {len(order)} stations finished in {a.work}")
    for n in ('joint_data.pkl', 'deckfeat.pkl', 'jr_D1_pilot.json', 'jr_D1.json', 'eod_report.txt', 'all_rig.txt'):
        print(f"  {n}: {'yes' if os.path.exists(os.path.join(a.work, n)) else 'no'}")
    return 0


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('step', choices=('stations', 'joint', 'jackknife', 'status'))
    ap.add_argument('--work', default=r'D:\rover_blocks\f4_deck')
    ap.add_argument('--pds', default=r'D:\data\m2020')
    ap.add_argument('--rpp', default=r'D:\code\RPP_f4', help='the RPP checkout that runs (its src)')
    ap.add_argument('--cmods', default=r'D:\rover_blocks\cmods_f4_seed', help='the camera models: the pf3 set')
    ap.add_argument('--frames', default=os.path.join(HERE, 'f4_deck_frames.json'))
    ap.add_argument('--settings', default=os.path.join(HERE, 'settings_f4_deck.json'))
    ap.add_argument('--label-index', default=r'D:\rover_blocks\camera_analysis\rover_frame_labels.json')
    ap.add_argument('--old-work', default=r'D:\rover_frame_eod_early', help="November's work folder, read only for the table")
    ap.add_argument('--status', default='', help='the status file (appended)')
    ap.add_argument('--part', type=int, default=1)
    ap.add_argument('--of', type=int, default=1)
    ap.add_argument('--parallel', type=int, default=2)
    ap.add_argument('--threads', type=int, default=6, help='RPP_THREADS of each station run (when not set outside)')
    ap.add_argument('--iters', type=int, default=60)
    ap.add_argument('--joint-timeout-h', type=float, default=12.0)
    ap.add_argument('--min-stations', type=int, default=150)
    ap.add_argument('--redo', action='store_true')
    a = ap.parse_args(argv)
    if not (1 <= a.part <= a.of):
        ap.error('--part K --of N needs 1 <= K <= N')
    os.makedirs(os.path.join(a.work, 'logs'), exist_ok=True)
    for what, p in (('RPP checkout', os.path.join(a.rpp, 'src', 'rpp', '__init__.py')), ('camera models', os.path.join(a.cmods, 'M2020_NL_fisheye_tangential.json')),
                    ('station frames', a.frames), ('settings', a.settings), ('package', os.path.join(PKG, 'joint_ba.py')),
                    ('shim', os.path.join(SHIM, 'src', 'mppp', '__init__.py'))):
        if not os.path.exists(p):
            log(a, f"NOT RUN - no {what}: {p}", status=True)
            return 2
    return {'stations': stations, 'joint': joint, 'jackknife': jackknife, 'status': status}[a.step](a)


if __name__ == '__main__':
    sys.exit(main())
