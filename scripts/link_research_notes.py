"""Make research notes clickable (run by pre-commit after check_research_bib.py on changes under research/).

- `path.ext` in backticks becomes a link to that file when exactly one file matches.
- `CitationKey` in backticks becomes a link to its line in research/references.bib (the bib holds the DOI). Existing
  key links are rewritten, so line numbers follow the regenerated bib.
Like a formatter: if a note changes, it is rewritten and the check fails; stage the result.
"""

import os
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
RESEARCH = ROOT / "research"
BIB = RESEARCH / "references.bib"
SKIP = {".git", ".venv", "node_modules", "data", "papers", "htmlcov"}
FILE_REF = re.compile(r"(?<!\[)`([^`\s*{}<>]+\.(?:md|py|csv|toml|bib|tex|json|pdf|yaml))`(?!\])")
KEY_REF = re.compile(r"\[`([A-Za-z][\w:-]+)`\]\([^)]*\)|(?<!\[)`([A-Za-z][\w:-]+)`(?!\])")
BASES = (RESEARCH, RESEARCH / "results", RESEARCH / "literature", ROOT / "src" / "anomalydetection")


def bib_lines() -> dict[str, int]:
    """Citation key -> line of its entry in references.bib."""
    found = (re.match(r"@\w+\{([^,\s]+),", line) for line in BIB.read_text().splitlines())
    return {m.group(1): i for i, m in enumerate(found, 1) if m}


def file_index() -> dict[str, list[Path]]:
    """File name -> every repo file with that name (outside SKIP)."""
    index: dict[str, list[Path]] = {}
    for p in ROOT.rglob("*"):
        if p.is_file() and not SKIP & set(p.relative_to(ROOT).parts):
            index.setdefault(p.name, []).append(p)
    return index


def resolve(ref: str, note: Path, index: dict[str, list[Path]]) -> Path | None:
    """The one file a backticked reference names, or None if it is missing or ambiguous."""
    for base in (note.parent, ROOT, *BASES):
        if (base / ref).is_file():
            return base / ref
    hits = index.get(Path(ref).name, [])
    return hits[0] if len(hits) == 1 and "/" not in ref else None


def link(text: str, note: Path, keys: dict[str, int], index: dict[str, list[Path]]) -> str:
    """Link file references and citation keys outside code fences."""
    bib = os.path.relpath(BIB, note.parent)

    def file_sub(m: re.Match[str]) -> str:
        target = resolve(m.group(1), note, index)
        return f"[`{m.group(1)}`]({os.path.relpath(target, note.parent)})" if target else m.group(0)

    def key_sub(m: re.Match[str]) -> str:
        key = m.group(1) or m.group(2)
        return f"[`{key}`]({bib}#L{keys[key]})" if key in keys else m.group(0)

    out, fence = [], False
    for line in text.splitlines(keepends=True):
        if line.lstrip().startswith("```"):
            fence = not fence
        out.append(line if fence else KEY_REF.sub(key_sub, FILE_REF.sub(file_sub, line)))
    return "".join(out)


def main() -> int:
    keys, index, changed = bib_lines(), file_index(), []
    for note in sorted(RESEARCH.rglob("*.md")):
        if "papers" in note.parts:
            continue
        text = note.read_text()
        new = link(text, note, keys, index)
        if new != text:
            note.write_text(new)
            changed.append(note.relative_to(ROOT))
    for path in changed:
        print(f"linked: {path}")
    return 1 if changed else 0


if __name__ == "__main__":
    sys.exit(main())
