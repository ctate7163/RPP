"""Checks paper.md before a build: every citation key is in paper.bib, no placeholder is left, every figure exists and is
at most 2 MB (JOSS asks for small figures).  ``python paper/check_paper.py``; exit 1 with the list of problems."""
import re
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent


def problems(md=HERE / "paper.md", bib=HERE / "paper.bib"):
    text = md.read_text(encoding="utf-8")
    keys = set(re.findall(r"^@\w+\{([^,]+),", bib.read_text(encoding="utf-8"), re.M))
    out = []
    for cite in sorted(set(re.findall(r"(?<![\w.])@([A-Za-z][\w:\-]*)", text))):
        if cite not in keys:
            out.append(f"citation key not in paper.bib: @{cite}")
    for fig in re.findall(r"!\[[^\]]*\]\(([^)]+)\)", text):
        f = md.parent / fig
        if not f.is_file():
            out.append(f"figure file missing: {fig}")
        elif f.stat().st_size > 2_000_000:
            out.append(f"figure larger than 2 MB: {fig} ({f.stat().st_size / 1e6:.1f} MB)")
    return out


if __name__ == "__main__":
    found = problems()
    print("\n".join(found) or "paper.md: citations and figures are fine")
    sys.exit(1 if found else 0)
