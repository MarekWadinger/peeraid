"""Link citation keys in research notes to their bib entries (pre-commit, after check_research_bib.py).

`CitationKey` in backticks becomes a link to its line in research/references.bib (the bib holds the DOI). Existing key
links are rewritten, so line numbers follow the regenerated bib. File references are linked and checked by the
doc-check-links hook (settings in .doc-checks.yaml).
Like a formatter: if a note changes, it is rewritten and the check fails; stage the result.
"""

import os
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
RESEARCH = ROOT / "research"
BIB = RESEARCH / "references.bib"
KEY_REF = re.compile(r"\[`([A-Za-z][\w:-]+)`\]\([^)]*\)|(?<!\[)`([A-Za-z][\w:-]+)`(?!\])")


def bib_lines() -> dict[str, int]:
    """Citation key -> line of its entry in references.bib."""
    found = (re.match(r"@\w+\{([^,\s]+),", line) for line in BIB.read_text().splitlines())
    return {m.group(1): i for i, m in enumerate(found, 1) if m}


def link(text: str, note: Path, keys: dict[str, int]) -> str:
    """Link citation keys outside code fences."""
    bib = os.path.relpath(BIB, note.parent)

    def key_sub(m: re.Match[str]) -> str:
        key = m.group(1) or m.group(2)
        return f"[`{key}`]({bib}#L{keys[key]})" if key in keys else m.group(0)

    out, fence = [], False
    for line in text.splitlines(keepends=True):
        if line.lstrip().startswith("```"):
            fence = not fence
        out.append(line if fence else KEY_REF.sub(key_sub, line))
    return "".join(out)


def main() -> int:
    keys, changed = bib_lines(), []
    for note in sorted(RESEARCH.rglob("*.md")):
        if "papers" in note.parts:
            continue
        text = note.read_text()
        new = link(text, note, keys)
        if new != text:
            note.write_text(new)
            changed.append(note.relative_to(ROOT))
    for path in changed:
        print(f"linked: {path}")
    return 1 if changed else 0


if __name__ == "__main__":
    sys.exit(main())
