import importlib.util
from pathlib import Path

_spec = importlib.util.spec_from_file_location(
    "link_research_notes", Path(__file__).resolve().parent.parent / "scripts" / "link_research_notes.py"
)
assert _spec and _spec.loader
lrn = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(lrn)


def test_link_refreshes_shifted_bib_line_and_links_bare_key_and_file(tmp_path, monkeypatch):
    # Arrange: a note with a stale key link, a bare key, a file reference and a code fence
    monkeypatch.setattr(lrn, "BIB", tmp_path / "references.bib")
    (tmp_path / "v6.md").write_text("x")
    note = tmp_path / "note.md"
    text = "[`Old2020Key`](references.bib#L3) and `New2021Key` see `v6.md`\n```\n`New2021Key`\n```\n"
    # Act
    out = lrn.link(text, note, {"Old2020Key": 9, "New2021Key": 12}, {})
    # Assert
    assert out.splitlines()[0] == (
        "[`Old2020Key`](references.bib#L9) and [`New2021Key`](references.bib#L12) see [`v6.md`](v6.md)"
    )
    assert out.splitlines()[2] == "`New2021Key`"  # code fences untouched
