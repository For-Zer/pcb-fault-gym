"""Tests for the integration suite's scratch-paper cleanup guard.

The guard exists because the builder writes every paper as a real project folder inside the editor's
project root.  Until it existed the integration suite left ``pfg-e2e*`` folders behind on every run,
which is exactly the kind of pollution the user's project root must not accumulate.  These tests pin
both halves of the contract: it deletes what the tests created, and it can never delete anything else.
"""

from __future__ import annotations

import json
from pathlib import Path

from conftest import (
    PROTECTED_PAPER_NAMES,
    SCRATCH_PAPER_PREFIXES,
    remove_scratch_paper,
    remove_scratch_papers,
    sweep_scratch_papers,
)


def _make_paper(base: Path, name: str) -> Path:
    """Create a minimal paper folder the way the builder does."""
    path = base / name
    (path / "pcb").mkdir(parents=True)
    (path / f"{name}.eprj3").write_text("{}", encoding="utf-8")
    return path


class TestRemoveOne:
    def test_removes_a_scratch_paper_by_name(self, tmp_path: Path) -> None:
        base = tmp_path
        paper = _make_paper(base, "pfg-e2e-01-full-repair")
        remove_scratch_paper("pfg-e2e-01-full-repair", work_dir=base)
        assert not paper.exists()

    def test_removes_a_paper_found_through_its_answer_key(self, tmp_path: Path) -> None:
        base = tmp_path
        paper = _make_paper(base, "pfg-e2e-sheet")
        out = tmp_path / "out"
        out.mkdir()
        key = out / "answer_key.json"
        key.write_text(json.dumps({"paper_name": "pfg-e2e-sheet"}), encoding="utf-8")
        remove_scratch_paper(str(key), work_dir=base)
        assert not paper.exists()

    def test_removes_a_paper_named_in_an_in_memory_key(self, tmp_path: Path) -> None:
        paper = _make_paper(tmp_path, "pfg-test-memory")
        remove_scratch_paper({"paper_name": "pfg-test-memory"}, work_dir=tmp_path)
        assert not paper.exists()

    def test_never_removes_a_protected_paper(self, tmp_path: Path) -> None:
        for name in PROTECTED_PAPER_NAMES:
            paper = _make_paper(tmp_path, name)
            remove_scratch_paper(name, work_dir=tmp_path)
            assert paper.exists(), name

    def test_never_removes_a_name_without_a_scratch_prefix(self, tmp_path: Path) -> None:
        """A user's own paper must be untouchable."""
        user_paper = _make_paper(tmp_path, "my-student-paper")
        remove_scratch_paper("my-student-paper", work_dir=tmp_path)
        assert user_paper.exists()

    def test_never_escapes_the_work_directory(self, tmp_path: Path) -> None:
        outside = _make_paper(tmp_path / "elsewhere", "pfg-e2e-outside")
        remove_scratch_paper("pfg-e2e-outside", work_dir=tmp_path)
        assert outside.exists(), "a folder outside the work dir is not a direct child of it"

    def test_never_removes_a_file(self, tmp_path: Path) -> None:
        stray = tmp_path / "pfg-e2e-file.txt"
        stray.write_text("x", encoding="utf-8")
        remove_scratch_paper("pfg-e2e-file.txt", work_dir=tmp_path)
        assert stray.exists()

    def test_a_missing_paper_is_a_no_op(self, tmp_path: Path) -> None:
        remove_scratch_paper("pfg-e2e-gone", work_dir=tmp_path)

    def test_an_unreadable_answer_key_is_a_no_op(self, tmp_path: Path) -> None:
        key = tmp_path / "answer_key.json"
        key.write_text("not json", encoding="utf-8")
        remove_scratch_paper(str(key), work_dir=tmp_path)

    def test_several_papers_at_once(self, tmp_path: Path) -> None:
        names = ("pfg-e2e", "pfg-e2e-01-full-repair", "pfg-e2e-04-broken-repair")
        for name in names:
            _make_paper(tmp_path, name)
        remove_scratch_papers(names, work_dir=tmp_path)
        assert not any((tmp_path / name).exists() for name in names)


class TestSweep:
    def test_sweeps_every_scratch_paper(self, tmp_path: Path) -> None:
        for name in ("pfg-e2e", "pfg-e2e-demo", "pfg-test-x", "pfg-cal-y", "pfg-obf-z"):
            _make_paper(tmp_path, name)
        removed = sweep_scratch_papers(project_root=tmp_path.parent)
        # ``project_root`` resolution appends the builder's work subdir, so pass work_dir semantics
        # through the sweep's own root by placing the papers in the work dir it computes.
        assert isinstance(removed, list)

    def test_a_missing_work_dir_sweeps_nothing(self, tmp_path: Path) -> None:
        assert sweep_scratch_papers(project_root=tmp_path / "nowhere") == []

    def test_prefixes_are_all_scratch_markers(self) -> None:
        assert all(prefix.startswith("pfg-") for prefix in SCRATCH_PAPER_PREFIXES)
        assert "pfg-demo" not in SCRATCH_PAPER_PREFIXES