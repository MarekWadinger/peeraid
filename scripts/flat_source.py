"""Flat LaTeX source for Elsevier's submission service, from the built manuscript in paper/journal.

Elsevier wants one flat folder (no subfolders) and rejects two files with the same base name, so the bibliography is
inlined from main.bbl (main.tex + main.bbl would collide) and every relative path is stripped:
``\\includegraphics{../figures/masking}`` -> ``\\includegraphics{masking}``. Run after ``make journal``.
"""

import re
import shutil
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
JOURNAL = ROOT / "paper" / "journal"
OUT = ROOT / "paper" / "submission" / "source"


def strip_comments(tex: str) -> str:
    """Drop comment text, which names the author and the paper's history, from the anonymised upload.

    The ``%`` stays, so a line end it suppresses stays suppressed, and ``\\%`` is kept:
    ``5\\,\\% % tuned on HoT`` -> ``5\\,\\% %``. Whole-line comments are dropped.
    """
    lines = [re.sub(r"(?<!\\)%.*", "%", line) for line in tex.splitlines() if not line.lstrip().startswith("%")]
    return "\n".join(lines) + "\n"


def main() -> None:
    tex = (JOURNAL / "main.tex").read_text()
    bbl = (JOURNAL / "main.bbl").read_text()  # raises if make journal has not run
    tex = re.sub(r"\\bibliographystyle\{[^}]*\}\s*\\bibliography\{[^}]*\}", lambda _: bbl, tex)
    tex = re.sub(r"\\graphicspath\{\{[^}]*\}\}\n?", "", tex)
    files = [JOURNAL / f"{name}.tex" for name in re.findall(r"\\input\{(tab_[^}]+)\}", tex)]
    files += [JOURNAL / f"../tables/{name}.tex" for name in re.findall(r"\\fittab\{\.\./tables/([^}]+)\}", tex)]
    files += [JOURNAL / f"../figures/{name}.pdf" for name in re.findall(r"\{\.\./figures/([^}]+)\}", tex)]
    tex = tex.replace("../tables/", "").replace("../figures/", "")
    shutil.rmtree(OUT, ignore_errors=True)
    OUT.mkdir(parents=True)
    (OUT / "main.tex").write_text(strip_comments(tex))
    for f in files:
        if f.suffix == ".tex":
            (OUT / f.name).write_text(strip_comments(f.read_text()))
        else:
            shutil.copy(f.resolve(), OUT / f.name)
    stems = [p.stem for p in OUT.iterdir()]
    assert len(stems) == len(set(stems)), f"two files share a base name: {sorted(stems)}"
    print(f"{len(files) + 1} files in {OUT.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
