"""Makes vf_station_cand.py from vf_station.py (18 Dec 2026, freeze 4): the VF list and the output file from the
environment, so every candidate VF can be measured in the station frames:
  VF_SEL   the VF list (default the package's vf_selected5.json)
  VF_OUT   the output .jsonl (default <work>\\vfst.jsonl); its chips go to <VF_OUT stem>_chips\\
vf_station.py is unchanged."""
import sys
from pathlib import Path
s = Path(sys.argv[1]).read_text(encoding="utf-8")
old = "SEL = json.load(open(_EC.K('vf_selected5.json')))"
new = ("SEL = json.load(open(os.environ.get('VF_SEL') or _EC.K('vf_selected5.json')))      # 18 Dec 2026: VF_SEL\n"
       "OUTF = os.environ.get('VF_OUT') or (A1 + 'vfst.jsonl')                              # 18 Dec 2026: VF_OUT\n"
       "CHIPS = os.path.splitext(OUTF)[0] + '_chips' + os.sep")
assert s.count(old) == 1; s = s.replace(old, new)
for a_, b_ in ((r"os.makedirs(A1 + 'vfst_chips', exist_ok=True)", "os.makedirs(CHIPS, exist_ok=True)"),
               (r"np.savez_compressed(A1 + f'vfst_chips/{stem}.npz', **chips)", "np.savez_compressed(CHIPS + f'{stem}.npz', **chips)"),
               (r"with open(A1 + 'vfst.jsonl', 'a') as fo:", "with open(OUTF, 'a') as fo:")):
    assert s.count(a_) == 1, a_; s = s.replace(a_, b_)
Path(sys.argv[2]).write_text(s, encoding="utf-8")
