"""Unit tests for multi-solution grading.

The acceptance criterion for this milestone is that the grader distinguishes the four real answer
types with 100 % accuracy.  These tests build each answer *in memory* from the synthetic answer key
(so they run offline and exhaustively), and the end-to-end suite repeats the same four cases against
sheets produced by the real editor.

Every assertion here is about a decision, not an implementation detail: which faults are credited,
which connections are reported missing, which defects are named, and — crucially — that a repair
which is *different* from the standard recipe still earns full marks.
"""

from __future__ import annotations

import copy
import json
from pathlib import Path

import pytest

from eda_core.netlist import ComponentInfo, NetlistGraph, PinRef

from pcb_fault_gym import exam_builder as eb
from pcb_fault_gym.faults import (
    AddWire,
    RenameDesignator,
    RenameNet,
    ReplaceComponent,
    SetComponentProperty,
    SetComponentRotation,
    SetPinNet,
    format_ohms,
    parse_ohms,
)
from pcb_fault_gym.grader import (
    ANSWER_KEY_SCHEMA,
    STATUS_FIXED,
    STATUS_PARTIAL,
    STATUS_STRUCTURE_BROKEN,
    STATUS_UNFIXED,
    GradeReport,
    GraderError,
    grade_netlist,
    grade_submission,
    graph_from_canonical,
    load_answer_key,
    load_submission,
)

VALUE_FAULT = "PFG-R-VALUE"
POLARITY_FAULT = "PFG-POLARITY"
OPEN_FAULT = "PFG-OPEN-NODE"


# ---------------------------------------------------------------------------
# Helpers that build the four real answer types in memory
# ---------------------------------------------------------------------------


@pytest.fixture()
def paper_graph(answer_key_payload):
    """The faulted paper, reconstructed from the key's own recorded state."""
    return graph_from_canonical(answer_key_payload["healthy_netlist"])


def _repair_value(graph, answer_key, *, value_text=None):
    """Replace the tampered resistor with its healthy nominal (or an equivalent in-band part).

    The nominal is taken from the **answer key**, never from the submission's current value: a
    repair helper that reads the tampered value would "repair" the paper back to the fault.
    """
    rule = _standard(answer_key, VALUE_FAULT)["value_tolerance"]["R2"]
    designator = "R2"
    return eb.replay_ops(
        graph,
        [
            ReplaceComponent(
                designator=designator,
                device_name="0402WGF1003TCE",
                expected_value=value_text or rule["nominal_text"],
            )
        ],
    )


def _repair_polarity_by_rotation(graph, answer_key):
    standard = _standard(answer_key, POLARITY_FAULT)
    designator = next(iter(standard["expected_rotations"]))
    return eb.replay_ops(
        graph,
        [
            SetComponentRotation(
                designator=designator,
                rotation=standard["expected_rotations"][designator],
            )
        ],
    )


def _repair_open(graph, answer_key):
    ops = []
    for pin_text, net in _standard(answer_key, OPEN_FAULT)["expected_pin_nets"].items():
        if pin_text in {"U2.2", "R3.1"}:
            designator, _, pin = pin_text.partition(".")
            ops.append(SetPinNet(designator=designator, pin=pin, net=net))
    return eb.replay_ops(graph, ops)


def _standard(answer_key, fault_id):
    for item in answer_key["standard_answers"]:
        if item["fault_id"] == fault_id:
            return item
    raise KeyError(fault_id)


def _full_repair(graph, answer_key):
    graph = _repair_value(graph, answer_key)
    graph = _repair_polarity_by_rotation(graph, answer_key)
    return _repair_open(graph, answer_key)


def _grade(submission, answer_key):
    return grade_netlist(submission, answer_key)


# ---------------------------------------------------------------------------
# Answer 1 — fully repaired
# ---------------------------------------------------------------------------


def test_full_repair_scores_exactly_one_hundred(faulted, answer_key_payload):
    healed = _full_repair(faulted, answer_key_payload)
    report = _grade(healed, answer_key_payload)
    assert report.score == pytest.approx(100.0)
    assert report.max_score == pytest.approx(100.0)
    assert report.percent == pytest.approx(100.0)
    assert report.passed is True
    assert report.new_damage == []
    assert [verdict.status for verdict in report.verdicts] == [STATUS_FIXED] * 3
    assert report.unrepaired_fault_ids == []


def test_full_repair_reports_no_unresolved_items(faulted, answer_key_payload):
    healed = _full_repair(faulted, answer_key_payload)
    report = _grade(healed, answer_key_payload)
    for verdict in report.verdicts:
        assert verdict.connectivity_ok
        assert verdict.parameters_ok
        assert verdict.unresolved == []
        assert verdict.full_credit


def test_grading_a_paper_that_is_still_broken_earns_nothing(faulted, answer_key_payload):
    report = _grade(faulted, answer_key_payload)
    assert report.score == pytest.approx(0.0)
    assert report.passed is False
    assert all(verdict.status != STATUS_FIXED for verdict in report.verdicts)
    assert set(report.unrepaired_fault_ids) == {VALUE_FAULT, POLARITY_FAULT, OPEN_FAULT}


# ---------------------------------------------------------------------------
# Answer 2 — equivalent repairs (the hard case)
# ---------------------------------------------------------------------------


def test_equivalent_value_part_earns_full_credit_for_the_value_fault(faulted, answer_key_payload):
    """A different but in-band real part is a correct repair."""
    repaired = _repair_value(faulted, answer_key_payload, value_text="95.3kΩ")
    report = _grade(repaired, answer_key_payload)
    verdict = _verdict(report, VALUE_FAULT)
    assert verdict.status == STATUS_FIXED
    assert verdict.earned == pytest.approx(verdict.weight)
    assert verdict.parameters_ok is True
    assert verdict.equivalent_repair is True


def test_equivalent_value_rule_uses_the_key_tolerance_not_the_literal_text(answer_key_payload):
    """±10 % accepts 95.3 kΩ; the paper's 220 kΩ is a 120 % error and rejects."""
    rule = _standard(answer_key_payload, VALUE_FAULT)["value_tolerance"]["R2"]
    band = rule["accepted_relative_band"]
    assert abs(95_300 - 100_000) / 100_000 <= band
    assert abs(220_000 - 100_000) / 100_000 > band


def test_out_of_band_value_is_rejected_even_if_the_wiring_is_right(faulted, answer_key_payload):
    repaired = _repair_value(faulted, answer_key_payload, value_text="47kΩ")
    repaired = _repair_polarity_by_rotation(repaired, answer_key_payload)
    repaired = _repair_open(repaired, answer_key_payload)
    report = _grade(repaired, answer_key_payload)
    verdict = _verdict(report, VALUE_FAULT)
    assert verdict.status == STATUS_PARTIAL
    assert verdict.connectivity_ok is True
    assert verdict.parameters_ok is False
    # The report must name the wrong value and the accepted band.
    messages = " ".join(item.get("message", "") for item in verdict.unresolved)
    assert "47kΩ" in messages
    assert "100kΩ" in messages


def test_polarity_repair_by_swapping_pin_nets_earns_full_credit(faulted, answer_key_payload):
    """Swapping the two pins' nets is equivalent to rotating the part back.

    Both routes land on the *same* pin→net relation, so the repair is indistinguishable from the
    standard one at netlist level — which is exactly why the grader must award full credit.  The
    ``equivalent_repair`` flag is for repairs that reach the right connectivity by a visibly
    different route (a renamed node or a different in-band part), not for this one.
    """
    standard = _standard(answer_key_payload, POLARITY_FAULT)
    ops = []
    for pin_text, net in standard["expected_pin_nets"].items():
        designator, _, pin = pin_text.partition(".")
        ops.append(SetPinNet(designator=designator, pin=pin, net=net))
    repaired = eb.replay_ops(faulted, ops)
    repaired = _repair_value(repaired, answer_key_payload)
    repaired = _repair_open(repaired, answer_key_payload)
    report = _grade(repaired, answer_key_payload)
    verdict = _verdict(report, POLARITY_FAULT)
    assert verdict.status == STATUS_FIXED
    assert verdict.connectivity_ok is True
    assert verdict.earned == pytest.approx(verdict.weight)
    assert report.score == pytest.approx(100.0)


def test_a_half_repaired_paper_does_not_mislabel_a_fixed_fault_as_equivalent(
    faulted, answer_key_payload
):
    """Regression: a fixed value fault sharing a net with an unfixed one.

    The value fault records the timer's pins because that is how its effect is observed, but it
    does not own their wiring.  When the open-node fault is still broken, the shared node is
    split — and the value fault must nevertheless be reported as a plain fix, not as an
    "equivalent repair".
    """
    half = _repair_polarity_by_rotation(
        _repair_value(faulted, answer_key_payload), answer_key_payload
    )
    report = _grade(half, answer_key_payload)
    value = _verdict(report, VALUE_FAULT)
    assert value.status == STATUS_FIXED
    assert value.equivalent_repair is False, (
        "a value repair must not be called equivalent just because another fault still splits "
        "a node that both share"
    )
    assert report.metadata["equivalent_repair_fault_ids"] == []


def test_equivalent_net_relabelling_earns_full_credit(faulted, answer_key_payload):
    """Renaming a node is a valid repair as long as the pins stay together."""
    healed = _full_repair(faulted, answer_key_payload)
    relabelled = eb.replay_ops(healed, [RenameNet(source="THR", target="TIMING_NODE")])
    report = _grade(relabelled, answer_key_payload)
    assert report.score == pytest.approx(100.0)
    assert all(verdict.status == STATUS_FIXED for verdict in report.verdicts)


def test_anti_copy_perturbation_baked_into_a_paper_is_score_neutral(
    faulted, answer_key_payload
):
    """A perturbation that ships *inside* the paper must not move its score.

    This is the anti-copy guarantee, tested the way the builder actually uses it: the paper's
    healthy baseline is the perturbed board, so the perturbation is part of the paper rather than
    something the student did.  Brand-new renumbering by a *student* is a different matter and is
    correctly treated as structural damage — see
    ``test_student_renumbering_of_a_supplied_part_is_structural_damage``.
    """
    from pcb_fault_gym.exam_builder import normalize_labels, replay_ops

    healed = _full_repair(faulted, answer_key_payload)
    perturbed_key = copy.deepcopy(answer_key_payload)
    aliases = {"R6": "A107", "CN1": "B108"}
    perturbed_baseline = replay_ops(
        graph_from_canonical(answer_key_payload["healthy_netlist"]),
        [RenameDesignator(source=source, target=target) for source, target in aliases.items()],
    )
    perturbed_key["healthy_netlist"] = perturbed_baseline.to_dict()
    perturbed_healed = replay_ops(
        healed, [RenameDesignator(source=source, target=target) for source, target in aliases.items()]
    )

    baseline = _grade(healed, answer_key_payload)
    perturbed = _grade(perturbed_healed, perturbed_key)
    assert perturbed.percent == pytest.approx(baseline.percent)
    assert perturbed.score == pytest.approx(100.0)
    # And the perturbation really is a relabelling: undoing it restores the original circuit.
    restored = normalize_labels(perturbed_baseline, designator_aliases={"R6": "A107", "CN1": "B108"})
    assert restored.nets == graph_from_canonical(answer_key_payload["healthy_netlist"]).nets


def test_student_renumbering_of_a_supplied_part_is_structural_damage(
    faulted, answer_key_payload
):
    """Renumbering a part the paper already assigned is not a repair; it breaks attribution."""
    healed = _full_repair(faulted, answer_key_payload)
    renumbered = eb.replay_ops(healed, [RenameDesignator(source="R6", target="A107")])
    report = _grade(renumbered, answer_key_payload)
    assert report.structure_ok is False
    assert report.score == pytest.approx(0.0)


def test_equivalent_repair_does_not_mask_a_missing_repair(faulted, answer_key_payload):
    """An equivalent repair of two faults still leaves the third unfixed."""
    repaired = _repair_value(faulted, answer_key_payload, value_text="95.3kΩ")
    standard = _standard(answer_key_payload, POLARITY_FAULT)
    swap = [
        SetPinNet(
            designator=pin_text.split(".")[0],
            pin=pin_text.split(".")[1],
            net=net,
        )
        for pin_text, net in standard["expected_pin_nets"].items()
    ]
    repaired = eb.replay_ops(repaired, swap)
    report = _grade(repaired, answer_key_payload)
    assert _verdict(report, VALUE_FAULT).status == STATUS_FIXED
    assert _verdict(report, POLARITY_FAULT).status == STATUS_FIXED
    assert _verdict(report, OPEN_FAULT).status != STATUS_FIXED
    assert report.score == pytest.approx(60.0)


# ---------------------------------------------------------------------------
# Answer 3 — only half repaired
# ---------------------------------------------------------------------------


def test_half_repair_scores_partially_and_names_the_missing_fault(faulted, answer_key_payload):
    repaired = _repair_value(faulted, answer_key_payload)
    repaired = _repair_polarity_by_rotation(repaired, answer_key_payload)
    report = _grade(repaired, answer_key_payload)
    assert report.score == pytest.approx(60.0)
    assert report.passed is False
    assert _verdict(report, VALUE_FAULT).status == STATUS_FIXED
    assert _verdict(report, POLARITY_FAULT).status == STATUS_FIXED
    open_verdict = _verdict(report, OPEN_FAULT)
    assert open_verdict.status in {STATUS_UNFIXED, STATUS_PARTIAL}
    assert open_verdict.earned == 0.0
    assert report.unrepaired_fault_ids == [OPEN_FAULT]


def test_half_repair_points_at_the_exact_pins_still_apart(faulted, answer_key_payload):
    repaired = _repair_value(faulted, answer_key_payload)
    repaired = _repair_polarity_by_rotation(repaired, answer_key_payload)
    report = _grade(repaired, answer_key_payload)
    open_verdict = _verdict(report, OPEN_FAULT)
    unresolved = {(item.get("a"), item.get("b")) for item in open_verdict.unresolved}
    # The split left U2.2 and R3.1 on their own node; both are named against the pins they lost.
    touched = {pin for pair in unresolved for pin in pair if pin}
    assert "U2.2" in touched or "R3.1" in touched
    assert open_verdict.connectivity_ok is False


def test_a_single_unrepaired_fault_costs_exactly_its_weight(faulted, answer_key_payload):
    for fault_id, repair in (
        (VALUE_FAULT, lambda g: _repair_polarity_by_rotation(g, answer_key_payload)),
        (POLARITY_FAULT, lambda g: _repair_value(g, answer_key_payload)),
    ):
        graph = repair(faulted)
        graph = _repair_open(graph, answer_key_payload)
        if fault_id == VALUE_FAULT:
            graph = _repair_open(graph, answer_key_payload)
        report = _grade(graph, answer_key_payload)
        weight = _verdict(report, fault_id).weight
        assert report.score == pytest.approx(100.0 - weight), fault_id


# ---------------------------------------------------------------------------
# Answer 4 — wrong repair that introduces a new bug
# ---------------------------------------------------------------------------


def test_wrong_value_and_new_short_are_both_reported(faulted, answer_key_payload):
    """The classic failure: a plausible-looking fix plus collateral damage."""
    repaired = _repair_value(faulted, answer_key_payload, value_text="47kΩ")
    repaired = _repair_polarity_by_rotation(repaired, answer_key_payload)
    repaired = _repair_open(repaired, answer_key_payload)
    # Introduce a short no fault explains: pull the timer's TRIG pin onto GND.
    broken = eb.replay_ops(repaired, [SetPinNet(designator="U2", pin="2", net="GND")])
    report = _grade(broken, answer_key_payload)
    assert _verdict(report, VALUE_FAULT).status == STATUS_PARTIAL
    assert report.new_damage, "a new short must be reported as fresh damage"
    kinds = {item["kind"] for item in report.new_damage}
    assert "extra_connection" in kinds or "missing_connection" in kinds
    # The damage penalty must actually reduce the score below the earned credit.
    assert report.score < report.metadata["earned_before_penalty"]
    assert report.passed is False


def test_new_short_is_named_with_the_offending_pins(faulted, answer_key_payload):
    healed = _full_repair(faulted, answer_key_payload)
    broken = eb.replay_ops(healed, [SetPinNet(designator="U2", pin="2", net="GND")])
    report = _grade(broken, answer_key_payload)
    assert report.new_damage
    text = json.dumps(report.new_damage, ensure_ascii=False)
    assert "U2.2" in text


def test_a_paper_that_only_introduces_damage_scores_zero(faulted, answer_key_payload):
    broken = eb.replay_ops(
        faulted, [SetPinNet(designator="U2", pin="2", net="GND")]
    )
    report = _grade(broken, answer_key_payload)
    assert report.score == pytest.approx(0.0)
    assert report.new_damage


def test_damage_penalty_is_bounded_by_the_paper_total(faulted, answer_key_payload):
    healed = _full_repair(faulted, answer_key_payload)
    # Short several pins; the penalty must never push the score below zero.
    broken = healed
    for pin, net in (("2", "GND"), ("6", "GND")):
        broken = eb.replay_ops(broken, [SetPinNet(designator="U2", pin=pin, net=net)])
    report = _grade(broken, answer_key_payload)
    assert report.score >= 0.0
    assert report.metadata["damage_penalty"] <= report.max_score


def test_structurally_vandalised_paper_cannot_earn_credit(faulted, answer_key_payload):
    healed = _full_repair(faulted, answer_key_payload)
    components = dict(healed.components)
    components.pop("D1")
    vandalised = NetlistGraph(
        components=components, nets=healed.nets, pin_to_net=healed.pin_to_net
    )
    report = _grade(vandalised, answer_key_payload)
    assert report.structure_ok is False
    assert report.score == pytest.approx(0.0)
    assert all(verdict.status == STATUS_STRUCTURE_BROKEN for verdict in report.verdicts)


def test_changing_a_parts_pin_set_is_structural_damage(faulted, answer_key_payload):
    healed = _full_repair(faulted, answer_key_payload)
    components = dict(healed.components)
    original = components["D1"]
    components["D1"] = ComponentInfo(
        designator="D1",
        name=original.name,
        value=original.value,
        pins={"1": "K", "2": "A", "3": "extra"},
        props={},
    )
    mutated = NetlistGraph(
        components=components, nets=healed.nets, pin_to_net=healed.pin_to_net
    )
    report = _grade(mutated, answer_key_payload)
    assert report.structure_ok is False


# ---------------------------------------------------------------------------
# Answer-key / submission loading
# ---------------------------------------------------------------------------


def test_load_answer_key_from_mapping_and_path(tmp_path, answer_key_payload):
    in_memory = load_answer_key(answer_key_payload)
    assert in_memory["schema"] == ANSWER_KEY_SCHEMA
    path = tmp_path / "key.json"
    path.write_text(json.dumps(answer_key_payload), encoding="utf-8")
    from_path = load_answer_key(path)
    assert from_path["faults"] == in_memory["faults"]


def test_load_answer_key_rejects_bad_schemas(tmp_path):
    with pytest.raises(GraderError):
        load_answer_key({"schema": "wrong", "healthy_netlist": {}, "faults": [], "standard_answers": []})
    with pytest.raises(GraderError):
        load_answer_key({"schema": ANSWER_KEY_SCHEMA, "healthy_netlist": {}, "faults": [1]})
    with pytest.raises(GraderError):
        load_answer_key(tmp_path / "missing.json")
    bad = tmp_path / "bad.json"
    bad.write_text("{not json", encoding="utf-8")
    with pytest.raises(GraderError):
        load_answer_key(bad)


def test_load_submission_accepts_a_canonical_graph_dump(tmp_path, faulted):
    path = tmp_path / "submission.json"
    path.write_text(json.dumps(faulted.to_dict()), encoding="utf-8")
    graph = load_submission(path)
    assert set(graph.components) == set(faulted.components)
    assert graph.nets == faulted.nets


def test_load_submission_accepts_a_raw_jlceda_netlist(tmp_path, real_netlist_payload):
    path = tmp_path / "raw.json"
    path.write_text(json.dumps(real_netlist_payload), encoding="utf-8")
    graph = load_submission(path)
    assert len(graph.components) == 26


def test_load_submission_accepts_a_graph_directly(faulted):
    assert load_submission(faulted).components.keys() == faulted.components.keys()


def test_load_submission_rejects_an_unsupported_path(tmp_path):
    with pytest.raises(GraderError):
        load_submission(tmp_path / "nope.txt")


def test_grade_submission_records_where_it_came_from(tmp_path, faulted, answer_key_payload):
    path = tmp_path / "submission.json"
    path.write_text(json.dumps(faulted.to_dict()), encoding="utf-8")
    report = grade_submission(path, answer_key_payload)
    assert report.metadata["submission"] == str(path)


def test_grade_report_serialises_cleanly(faulted, answer_key_payload):
    healed = _full_repair(faulted, answer_key_payload)
    report = _grade(healed, answer_key_payload)
    payload = json.loads(report.to_json())
    assert payload["score"] == pytest.approx(100.0)
    assert payload["percent"] == pytest.approx(100.0)
    assert len(payload["verdicts"]) == 3
    assert payload["unrepaired_fault_ids"] == []
    for verdict in payload["verdicts"]:
        assert verdict["status"] == STATUS_FIXED
        assert verdict["earned"] == pytest.approx(verdict["weight"])


# ---------------------------------------------------------------------------
# Four-way confusion matrix: the acceptance criterion, exhaustively
# ---------------------------------------------------------------------------


def test_grader_distinguishes_all_four_answer_types_exactly(faulted, answer_key_payload):
    """The headline acceptance test, offline.

    Builds each of the four answer types and asserts the exact score and the exact set of credited
    faults.  This is the same matrix the end-to-end suite reproduces against real editor-made
    sheets, so a regression in either path fails loudly here.
    """
    # 1) fully repaired
    full = _full_repair(faulted, answer_key_payload)
    # 2) equivalent repair: different part value + net-label route
    equivalent = _repair_value(faulted, answer_key_payload, value_text="95.3kΩ")
    equivalent = _repair_polarity_by_rotation(equivalent, answer_key_payload)
    equivalent = _repair_open(equivalent, answer_key_payload)
    equivalent = eb.replay_ops(equivalent, [RenameNet(source="THR", target="TIMING")])
    # 3) half repaired: value + polarity only
    half = _repair_polarity_by_rotation(
        _repair_value(faulted, answer_key_payload), answer_key_payload
    )
    # 4) wrong repair with a new bug: 47 kΩ, polarity left reversed, open node bridged, plus a
    #    TRIG-to-GND short that no fault explains
    wrong = _repair_value(faulted, answer_key_payload, value_text="47kΩ")
    wrong = _repair_open(wrong, answer_key_payload)
    wrong = eb.replay_ops(wrong, [SetPinNet(designator="U2", pin="2", net="GND")])

    cases = {
        "full": (_grade(full, answer_key_payload), 100.0, {VALUE_FAULT, POLARITY_FAULT, OPEN_FAULT}),
        "equivalent": (
            _grade(equivalent, answer_key_payload),
            100.0,
            {VALUE_FAULT, POLARITY_FAULT, OPEN_FAULT},
        ),
        "half": (_grade(half, answer_key_payload), 60.0, {VALUE_FAULT, POLARITY_FAULT}),
        "wrong": (_grade(wrong, answer_key_payload), 0.0, set()),
    }

    for label, (report, expected_score, expected_credited) in cases.items():
        assert report.score == pytest.approx(expected_score), (
            f"{label}: expected {expected_score}, got {report.score} ({report.summary})"
        )
        credited = {
            verdict.fault_id for verdict in report.verdicts if verdict.status == STATUS_FIXED
        }
        assert credited == expected_credited, f"{label}: credited {credited}"

    # And the four reports must be mutually distinguishable.  Full and equivalent *both* score
    # 100 by design — that is the multi-solution promise — so they are separated by the
    # equivalent-repair flag rather than by score.
    assert cases["full"][0].score == pytest.approx(cases["equivalent"][0].score)
    assert any(v.equivalent_repair for v in cases["equivalent"][0].verdicts)
    assert not any(v.equivalent_repair for v in cases["full"][0].verdicts)
    assert cases["half"][0].score < cases["full"][0].score
    assert cases["wrong"][0].score < cases["half"][0].score
    assert _grade(wrong, answer_key_payload).new_damage, "wrong answer must report damage"


def test_wrong_repair_is_reported_even_when_it_earns_no_credit(faulted, answer_key_payload):
    """The wrong answer credits nothing but still explains exactly what is wrong."""
    wrong = _repair_value(faulted, answer_key_payload, value_text="47kΩ")
    wrong = _repair_open(wrong, answer_key_payload)
    wrong = eb.replay_ops(wrong, [SetPinNet(designator="U2", pin="2", net="GND")])
    report = _grade(wrong, answer_key_payload)
    assert report.score == pytest.approx(0.0)
    credited = {v.fault_id for v in report.verdicts if v.status == STATUS_FIXED}
    assert credited == set()
    # Every fault must be named as not fixed, and the collateral short must be reported.
    assert {v.fault_id for v in report.verdicts if v.status != STATUS_FIXED} == {
        VALUE_FAULT, POLARITY_FAULT, OPEN_FAULT
    }
    assert report.new_damage


def test_four_answer_types_are_distinguishable_by_their_verdict_patterns(
    faulted, answer_key_payload
):
    full = _grade(_full_repair(faulted, answer_key_payload), answer_key_payload)
    half = _grade(
        _repair_polarity_by_rotation(_repair_value(faulted, answer_key_payload), answer_key_payload),
        answer_key_payload,
    )
    signatures = {
        "full": tuple(verdict.status for verdict in full.verdicts),
        "half": tuple(verdict.status for verdict in half.verdicts),
    }
    assert signatures["full"] == (STATUS_FIXED, STATUS_FIXED, STATUS_FIXED)
    assert signatures["half"][0] == STATUS_FIXED
    assert signatures["half"][1] == STATUS_FIXED
    assert signatures["half"][2] != STATUS_FIXED
    assert signatures["full"] != signatures["half"]


def _verdict(report: GradeReport, fault_id: str):
    for verdict in report.verdicts:
        if verdict.fault_id == fault_id:
            return verdict
    raise KeyError(f"{fault_id} missing from report: {[v.fault_id for v in report.verdicts]}")