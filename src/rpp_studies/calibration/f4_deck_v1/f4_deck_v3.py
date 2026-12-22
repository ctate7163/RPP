"""f4 step 1 on the pf3-final seed, with every candidate VF measured in the station frames (18 Dec 2026).

f4_deck_v1.py stations / joint / jackknife, and f4_deck_v2.py joint_pp / jackknife_pp, unchanged, with one addition to
the station step: after vf_station.py (the 24 VFs of vf_selected5.json -> vfst.jsonl), vf_station_cand.py measures the
149 candidates of vf_candidates_f4.json (those 24 plus vic_marks.json's other 125) in the same frames, while the
images are still there -> <work>\\vfst_cand.jsonl (Christian 13:42: "update the D1 tests to use high quality VFs").

    python f4_deck_v3.py stations|joint|jackknife|joint_pp|jackknife_pp  [the drivers' options]
"""
import json, os, sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import f4_deck_v1 as V                                           # noqa: E402

CAND = os.path.join(V.PKG, 'vf_candidates_f4.json')
_run = V.run


def _drop(path, tag):
    if not os.path.exists(path):
        return
    with V.LOCK:
        lines = open(path, encoding='utf-8').read().splitlines()
        keep = [l for l in lines if l.strip() and json.loads(l).get('tag') != tag]
        if len(keep) != len(lines):
            open(path + '.tmp', 'w', encoding='utf-8').write(''.join(l + '\n' for l in keep))
            os.replace(path + '.tmp', path)


def run(a, cmd, logname, extra=None, timeout=None, cwd=None):
    # 19 Dec 2026: deckfeat_f4.py leaves out a station with no usable deck point (S052D2824 on the pf3 seed: 3 frames,
    # 0 deck-box points), where deckfeat.py stopped with "data must be of shape (n, m)" and D1 failed at 20:54
    if len(cmd) > 1 and os.path.basename(str(cmd[1])) == 'deckfeat.py':
        cmd = [cmd[0], os.path.join(V.PKG, 'deckfeat_f4.py')] + list(cmd[2:])
    rc = _run(a, cmd, logname, extra=extra, timeout=timeout, cwd=cwd)
    if len(cmd) > 1 and os.path.basename(str(cmd[1])) == 'vf_station.py' and logname.startswith('vfst_'):
        st = logname[len('vfst_'):-len('.txt')]
        out = os.path.join(a.work, 'vfst_cand.jsonl')
        _drop(out, st)
        ex = dict(extra or {}); ex.update({'VF_SEL': CAND, 'VF_OUT': out})
        rc2 = _run(a, [cmd[0], os.path.join(V.PKG, 'vf_station_cand.py')] + list(cmd[2:]), f'vfcand_{st}.txt',
                   extra=ex, timeout=timeout, cwd=cwd)
        V.log(a, f"{st}: candidate VFs measured (vf_station_cand exit {rc2})")
    return rc


V.run = run

if __name__ == '__main__':
    if len(sys.argv) > 1 and sys.argv[1] in ('joint_pp', 'jackknife_pp'):
        import f4_deck_v2 as V2
        sys.exit(V2.main(sys.argv[1:]))
    sys.exit(V.main(sys.argv[1:]))
