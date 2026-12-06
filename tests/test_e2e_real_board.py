"""End-to-end acceptance test against the real 555 board and the real editor.

This is the test the milestone's acceptance criterion names, run for real:

* copy the healthy ``呼吸灯板-555`` board (never the original),
* inject the three stealth faults through the live ``lceda-pro`` CLI,
* close and **reopen** the paper from disk and prove it still opens,
* export the reopened netlist and prove it differs from the healthy board only in the planned
  faults,
* measure that all three faults are invisible to the editor's own checks,
* build the four reference answer sheets through the editor and grade them, asserting that the
  grader reaches the expected conclusion for every one of them.

It is marked ``integration`` because it needs the desktop editor running with the real board on
disk.  ``pytest -m "not integration"`` skips it; the default ``pytest`` run includes it.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from eda_core.cli import EdaCliClient

from pcb_fault_gym import exam_builder as eb
from pcb_fault_gym.demo import build_reference_answers, run_demo
from pcb_fault_gym.faults import PLAYBOOK, HiddenNodeSplit, PolarityReversal, TimingResistorTamper
from pcb_fault_gym.grader import (
    STATUS_FIXED,
    graph_from_canonical,
    grade_submission,
    load_answer_key,
)

pytestmark = pytest.mark.integration

BASE_BOARD = Path(eb.DEFAULT_BASE_BOARD)
PROJECT_ROOT = Path(eb.DEFAULT_PROJECT_ROOT)


def _editor_reachable() -> bool:
    """True when the desktop editor's CLI answers ``doctor`` with a live bridge."""
    try:
        client = EdaCliClient.detect()
        doctor = client.doctor()
        return bool(doctor.get("connected"))
    except Exception:  # noqa: BLE001 - any failure means "not available"
        return False


@pytest.fixture(scope="module")
def cli() -> EdaCliClient:
    if not _editor_reachable():
        pytest.skip(
            "the JLCEDA Pro desktop editor is not running; the integration suite needs it"
        )
    return EdaCliClient.detect()


@pytest.fixture(scope="module")
def base_board() -> Path:
    if not BASE_BOARD.exists():  # pragma: no cover - environment fact
        pytest.skip(f"the real base board is not present: {BASE_BOARD}")
    return BASE_BOARD


@pytest.fixture(scope="module")
def built_paper(cli, base_board, tmp_path_factory):
    """Build one real paper once for the whole module, and delete it afterwards.

    The paper is a real project folder in the editor's project root, so the module has to clean it
    up; ``remove_scratch_paper`` refuses to touch anything that is not a ``pfg-e2e*`` direct child.
    """
    from conftest import remove_scratch_paper

    out = tmp_path_factory.mktemp("pfg-e2e")
    spec = eb.ExamSpec(
        base_board=str(base_board),
        paper_name="pfg-e2e",
        fault_ids=PLAYBOOK,
        seed=7,
        cli=cli,
    )
    package = eb.build_exam(spec, out_dir=out, verbose=False)
    try:
        yield package
    finally:
        remove_scratch_paper(package)


# ---------------------------------------------------------------------------
# The paper itself
# ---------------------------------------------------------------------------


def test_paper_project_exists_and_reopens(built_paper, cli):
    """The delivered exam project exists on disk and opens cleanly in a fresh session."""
    assert built_paper.manifest_path.exists()
    assert built_paper.project_dir.is_dir()

    reopened = eb._open_and_read(cli, built_paper.manifest_path)
    assert reopened["state"] == "ready"
    assert reopened["treeReady"] is True
    assert reopened["identity"]["pageName"]
    graph = eb.parse_jlceda_netlist(reopened["snapshot"]["netlist"])
    assert len(graph.components) == 26
    # The paper must still be a real board, not a degenerate one.
    assert len(graph.nets) >= 20


def test_answer_key_is_written_with_the_full_schema(built_paper):
    key = load_answer_key(built_paper.answer_key_path)
    assert key["schema"] == eb.ANSWER_KEY_SCHEMA
    assert key["total_weight"] == pytest.approx(100.0)
    assert len(key["faults"]) == 3
    assert len(key["standard_answers"]) == 3
    assert set(PLAYBOOK) == {fault["fault_id"] for fault in key["faults"]}
    for fault in key["faults"]:
        assert fault["ops"], f"{fault['fault_id']} recorded no ops"
        assert "observable" in fault["impact"]
        assert "stealth" in fault
    # The standard-answer netlist is present and is the paper's *own* healthy baseline.
    healthy = graph_from_canonical(key["healthy_netlist"])
    assert len(healthy.components) == 26


def test_every_fault_is_invisible_to_the_engineers_own_checks(built_paper):
    key = built_paper.answer_key
    stealth = key["stealth"]
    assert stealth["faults_total"] == 3
    assert stealth["faults_invisible_to_erc"] == 3
    assert stealth["concealment_rate"] == pytest.approx(1.0)
    assert stealth["visible_fault_ids"] == []
    assert stealth["new_erc_rules"] == {}
    for fault in key["faults"]:
        assert fault["stealth"]["visible_to_erc"] is False, (
            f"{fault['fault_id']} became visible to ERC: "
            f"{json.dumps(fault['stealth'], ensure_ascii=False)}"
        )
        assert fault["stealth"]["erc_identical"] is True
        assert fault["stealth"]["realised_in_paper"] is True


def test_reopened_paper_differs_from_healthy_only_in_the_planned_faults(built_paper):
    """The 'one-veto' requirement: no corruption, no extra defects."""
    key = built_paper.answer_key
    verification = key["verification"]
    gate = verification["paper_reopens"]
    assert gate["state"] == "ready"
    assert gate["netlist_identical_to_injected"] is True
    assert gate["only_expected_faults"] is True
    assert gate["session_vs_reopen"]["f1"] == pytest.approx(1.0)
    assert gate["session_vs_reopen"]["missing_connections"] == []
    assert gate["session_vs_reopen"]["extra_connections"] == []


def test_original_board_was_never_modified(built_paper):
    gate = built_paper.answer_key["verification"]["original_untouched"]
    assert gate["untouched"] is True
    assert gate["diff"] == {"added": [], "removed": [], "changed": []}
    assert gate["sha256_before"] == gate["sha256_after"]


def test_write_barriers_settled(built_paper):
    barriers = built_paper.answer_key["verification"]["write_barriers"]
    assert barriers["persist_ok"] is True
    assert barriers["consistent_ok"] is True
    assert barriers["ops"]
    assert all(item["ok"] for item in barriers["ops"])
    assert all(item["persist_ok"] for item in barriers["per_group_barriers"])


def test_anti_copy_perturbation_is_recorded_and_neutral(built_paper):
    key = built_paper.answer_key
    assert key["perturbation"] is not None
    assert key["perturbation"]["seed"] == 7
    assert key["perturbation"]["ops"]
    neutral = key["verification"]["perturbation_neutral"]
    assert neutral["topologically_equivalent"] is True
    assert neutral["component_diffs"] == 0


# ---------------------------------------------------------------------------
# Quantified fault evidence
# ---------------------------------------------------------------------------


def test_resistor_fault_is_quantified_with_a_real_rc_model(built_paper):
    fault = _fault(built_paper.answer_key, TimingResistorTamper.fault_id)
    impact = fault["impact"]
    assert impact["healthy"]["value"] == "100kΩ"
    assert impact["faulted"]["value"] == "220kΩ"
    assert impact["period_scale"] == pytest.approx(2.2, rel=1e-3)
    assert impact["frequency_change"]["relative_pct"] == pytest.approx(-54.5454, rel=1e-3)
    rc = impact["rc_time_constants"]["net_a"]
    assert rc["net"] == "THR"
    assert rc["healthy_s"] == pytest.approx(0.1, rel=1e-6)
    assert rc["faulted_s"] == pytest.approx(0.22, rel=1e-6)
    # The netlist delta proves the fault landed and touched no connectivity.
    assert fault["delta"]["value_changes"][0]["designator"] == "R2"
    assert fault["delta"]["missing_connections"] == []


def test_polarity_fault_has_a_netlist_change_proof(built_paper):
    fault = _fault(built_paper.answer_key, PolarityReversal.fault_id)
    impact = fault["impact"]
    assert impact["pin_net_healthy"] != impact["pin_net_faulted"]
    assert sorted(impact["pin_net_healthy"].items()) != sorted(impact["pin_net_faulted"].items())
    assert impact["current"]["healthy_forward_current_ma"] == pytest.approx(3.0)
    assert impact["current"]["faulted_forward_current_ma"] == 0.0
    # The recorded netlist delta must equal the pin swap.
    delta = fault["delta"]
    assert len(delta["missing_connections"]) == len(delta["extra_connections"]) > 0
    assert delta["value_changes"] == []


def test_open_node_fault_has_a_missing_connection_proof(built_paper):
    fault = _fault(built_paper.answer_key, HiddenNodeSplit.fault_id)
    impact = fault["impact"]
    assert impact["node"] == "THR"
    assert impact["split_name"] == "THR_SPLIT"
    assert impact["connections_lost"] == 6
    delta = fault["delta"]
    assert len(delta["missing_connections"]) == 6
    assert delta["extra_connections"] == []
    assert {item["a"] for item in delta["missing_connections"]} | {
        item["b"] for item in delta["missing_connections"]
    } >= {"U2.2", "R3.1"}


# ---------------------------------------------------------------------------
# The four real answer sheets
# ---------------------------------------------------------------------------


@pytest.fixture(scope="module")
def reference_outcomes(built_paper, cli, tmp_path_factory):
    """Build the four reference sheets and delete the paper folders they create."""
    from conftest import remove_scratch_papers

    out = tmp_path_factory.mktemp("pfg-e2e-sheets")
    outcomes = build_reference_answers(built_paper, out, cli=cli, verbose=False)
    try:
        yield outcomes
    finally:
        # ``ReferenceOutcome`` carries no paper name, so the folders are located by their own
        # ``name`` field; the session-level sweep is the safety net for anything missed here.
        names = [
            getattr(getattr(outcome, "sheet", None), "name", "")
            for outcome in outcomes
        ]
        remove_scratch_papers([name for name in names if name])


def test_four_reference_sheets_are_built_and_graded(reference_outcomes):
    assert len(reference_outcomes) == 4
    assert all(outcome.report.verdicts for outcome in reference_outcomes)
    assert all(outcome.manifest.exists() for outcome in reference_outcomes)


def test_every_reference_sheet_gets_the_expected_conclusion(reference_outcomes):
    """The 100 %-accuracy acceptance criterion, on real editor-made sheets."""
    problems = []
    for outcome in reference_outcomes:
        for mismatch in outcome.mismatches:
            problems.append(f"{outcome.sheet.name}: {mismatch}")
    assert not problems, "\n".join(problems)


def test_fully_repaired_sheet_scores_one_hundred(reference_outcomes):
    outcome = _outcome(reference_outcomes, "01-full-repair")
    assert outcome.report.score == pytest.approx(100.0)
    assert outcome.report.passed is True
    assert outcome.report.new_damage == []
    assert all(verdict.status == STATUS_FIXED for verdict in outcome.report.verdicts)


def test_equivalent_repair_sheet_scores_one_hundred(reference_outcomes):
    """Different-but-valid repairs must be indistinguishable from the standard answer."""
    outcome = _outcome(reference_outcomes, "02-equivalent-repair")
    assert outcome.report.score == pytest.approx(100.0)
    assert outcome.report.passed is True
    assert any(verdict.equivalent_repair for verdict in outcome.report.verdicts)


def test_half_repaired_sheet_gets_partial_credit_and_a_precise_omission(
    reference_outcomes, built_paper
):
    outcome = _outcome(reference_outcomes, "03-half-repair")
    report = outcome.report
    assert 0.0 < report.score < 100.0
    assert report.passed is False
    incomplete = [verdict for verdict in report.verdicts if verdict.status != STATUS_FIXED]
    assert len(incomplete) == 1
    assert incomplete[0].fault_id == HiddenNodeSplit.fault_id
    assert incomplete[0].earned == 0.0
    # The omission must be pinpointed, not merely counted.
    assert incomplete[0].unresolved
    text = json.dumps(incomplete[0].unresolved, ensure_ascii=False)
    assert "U2.2" in text or "R3.1" in text


def test_broken_sheet_is_penalised_and_names_the_new_bug(reference_outcomes):
    outcome = _outcome(reference_outcomes, "04-broken-repair")
    report = outcome.report
    assert report.passed is False
    assert report.score < 100.0
    assert report.new_damage, "a new bug must be reported"
    # Exact attribution: the wrong value is named, and the short shows up as a connection defect.
    assert any(verdict.parameters_ok is False for verdict in report.verdicts)
    kinds = {item["kind"] for item in report.new_damage}
    assert kinds & {"extra_connection", "missing_connection"}
    for verdict in report.verdicts:
        if verdict.status != STATUS_FIXED:
            assert verdict.unresolved or verdict.detail


def test_grading_the_repaired_sheet_again_from_disk_is_stable(reference_outcomes, built_paper, cli):
    """Re-grading a sheet months later must give the same answer (a reviewer's check)."""
    outcome = _outcome(reference_outcomes, "01-full-repair")
    again = grade_submission(outcome.manifest, built_paper.answer_key_path, cli=cli)
    assert again.score == pytest.approx(outcome.report.score)
    assert [verdict.status for verdict in again.verdicts] == [
        verdict.status for verdict in outcome.report.verdicts
    ]


# ---------------------------------------------------------------------------
# The demo report
# ---------------------------------------------------------------------------


def test_demo_run_reports_full_success(cli, base_board, tmp_path):
    spec = eb.ExamSpec(
        base_board=str(base_board),
        paper_name="pfg-e2e-demo",
        fault_ids=PLAYBOOK,
        seed=7,
        cli=cli,
    )
    result = run_demo(spec, out_dir=tmp_path, verbose=False)
    acceptance = result["acceptance"]
    assert acceptance["paper_built"] is True
    assert acceptance["paper_reopens"] is True
    assert acceptance["only_expected_faults"] is True
    assert acceptance["original_board_untouched"] is True
    assert acceptance["concealment_rate"] == pytest.approx(1.0)
    assert acceptance["sheets_graded"] == 4
    assert acceptance["sheets_correct"] == 4
    assert acceptance["all_conclusions_correct"] is True
    report_path = Path(result["report_path"])
    assert report_path.exists()
    payload = json.loads(report_path.read_text(encoding="utf-8"))
    assert payload["schema"] == "pcb-fault-gym/demo-report@1"
    assert len(payload["sheets"]) == 4


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _fault(answer_key, fault_id):
    for fault in answer_key["faults"]:
        if fault["fault_id"] == fault_id:
            return fault
    raise KeyError(fault_id)


def _outcome(outcomes, name):
    for outcome in outcomes:
        if outcome.sheet.name == name:
            return outcome
    raise KeyError(f"{name}: {[o.sheet.name for o in outcomes]}")