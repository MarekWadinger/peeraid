import importlib.util
from pathlib import Path

import pytest

_spec = importlib.util.spec_from_file_location(
    "check_research_bib", Path(__file__).resolve().parent.parent / "scripts" / "check_research_bib.py"
)
assert _spec and _spec.loader
crb = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(crb)


def test_entries_nested_braces_and_comments_skipped():
    text = "@comment{x}\n@article{a1, doi={10.1/X}}\n@misc{b2, title={T {nested}}}"
    assert crb.entries(text) == [("a1", "@article{a1, doi={10.1/X}}"), ("b2", "@misc{b2, title={T {nested}}}")]


@pytest.fixture
def research(tmp_path, monkeypatch):
    (tmp_path / "bib").mkdir()
    monkeypatch.setattr(crb, "RESEARCH", tmp_path)
    monkeypatch.setattr(crb, "MERGED", tmp_path / "references.bib")
    return tmp_path


def test_main_clean_tree_regenerates_once_then_passes(research):
    (research / "bib" / "01_a.bib").write_text("@article{smith2020paper, doi={10.1/A}}\n")
    (research / "note.md").write_text("Cites `smith2020paper`.\n")
    assert crb.main() == 1  # first run writes the stale references.bib
    assert crb.main() == 0
    assert "smith2020paper" in (research / "references.bib").read_text()


def test_main_same_doi_new_key_fails(research, capsys):
    (research / "bib" / "01_a.bib").write_text("@article{smith2020paper, doi={10.1/A}}\n")
    (research / "bib" / "02_b.bib").write_text("@article{Smith2020Alias, doi={https://doi.org/10.1/a}}\n")
    crb.main()
    assert crb.main() == 1
    assert "Smith2020Alias repeats smith2020paper" in capsys.readouterr().out


def test_main_unknown_cited_key_fails(research, capsys):
    (research / "bib" / "01_a.bib").write_text("@article{smith2020paper, doi={10.1/A}}\n")
    (research / "note.md").write_text("Cites `jones2021missing`.\n")
    crb.main()
    assert crb.main() == 1
    assert "jones2021missing" in capsys.readouterr().out
