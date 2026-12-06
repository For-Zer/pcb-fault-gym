"""Unit tests for the exam builder's offline machinery.

The builder's *editor* path is integration-only (marked ``integration`` and exercised in
``test_e2e_real_board.py``).  What is unit-tested here is everything the builder decides before
and after touching the editor: filesystem safety, the in-memory op replay that predicts a plan's
netlist delta, ERC fingerprints, per-fault evidence attribution, the standard answers, and the
"only the planned faults appeared" gate.  Those are exactly the parts whose failure would make a
built paper silently wrong.
"""

from __future__ import annotations

import json

import pytest

from eda_core.netlist import NetlistGraph, compare_pin_net_pairs, is_topologically_equivalent

from pcb_fault_gym import exam_builder as eb
from pcb_fault_gym.faults import (
    PLAYBOOK,
    AddWire,
    HiddenNodeSplit,
    PolarityReversal,
    RenameDesignator,
    RenameNet,
    ReplaceComponent,
    SetComponentProperty,
    SetComponentRotation,
    SetPinNet,
    TimingResistorTamper,
    build_perturbation_ops,
)


# ---------------------------------------------------------------------------
# Filesystem safety
# ---------------------------------------------------------------------------


def test_project_tree_hash_is_stable_and_path_keyed(tmp_path):
    project = tmp_path / "board"
    (project / "sch").mkdir(parents=True)
    (project / "board.eprj3").write_text('{"name": "board"}', encoding="utf-8")
    (project / "sch" / "P1.esch2").write_text("records", encoding="utf-8")

    first = eb.project_tree_hash(project)
    second = eb.project_tree_hash(project)
    assert first == second
    assert set(first) == {"board.eprj3", "sch/P1.esch2"}, "keys must be POSIX relative paths"
    assert all(len(digest) == 64 for digest in first.values())

    (project / "sch" / "P1.esch2").write_text("changed", encoding="utf-8")
    third = eb.project_tree_hash(project)
    assert third != first


def test_tree_diff_reports_added_removed_changed():
    before = {"a": "1", "b": "2", "c": "3"}
    after = {"a": "1", "c": "9", "d": "4"}
    diff = eb.tree_diff(before, after)
    assert diff == {"added": ["d"], "removed": ["b"], "changed": ["c"]}


def test_copy_board_renames_manifest_and_syncs_name(tmp_path):
    source = tmp_path / "original"
    source.mkdir()
    (source / "original.eprj3").write_text(
        json.dumps({"name": "original", "format": "folder"}), encoding="utf-8"
    )
    (source / "payload.txt").write_text("data", encoding="utf-8")

    manifest = eb.copy_board(source, tmp_path / "copy")
    assert manifest.name == "copy.eprj3"
    payload = json.loads(manifest.read_text(encoding="utf-8"))
    assert payload["name"] == "copy"
    assert payload["format"] == "folder"
    assert (tmp_path / "copy" / "payload.txt").read_text(encoding="utf-8") == "data"
    # The source must be untouched.
    assert (source / "original.eprj3").exists()
    assert not (source / "copy.eprj3").exists()


def test_copy_board_accepts_the_manifest_path_as_well_as_the_folder(tmp_path):
    source = tmp_path / "original"
    source.mkdir()
    (source / "original.eprj3").write_text(json.dumps({"name": "original"}), encoding="utf-8")

    from_manifest = eb.copy_board(source / "original.eprj3", tmp_path / "a")
    from_folder = eb.copy_board(source, tmp_path / "b")
    assert from_manifest.name == "a.eprj3"
    assert from_folder.name == "b.eprj3"


def test_copy_board_refuses_to_overwrite_without_permission(tmp_path):
    source = tmp_path / "original"
    source.mkdir()
    (source / "original.eprj3").write_text("{}", encoding="utf-8")
    eb.copy_board(source, tmp_path / "copy")
    with pytest.raises(eb.BuilderError):
        eb.copy_board(source, tmp_path / "copy", overwrite=False)


def test_copy_board_rejects_missing_and_non_project_sources(tmp_path):
    with pytest.raises(eb.BuilderError):
        eb.copy_board(tmp_path / "nope", tmp_path / "out")
    single_file = tmp_path / "board.eprj2"
    single_file.write_text("{}", encoding="utf-8")
    with pytest.raises(eb.BuilderError, match="folder .eprj3"):
        eb.copy_board(single_file, tmp_path / "out")
    empty_dir = tmp_path / "empty"
    empty_dir.mkdir()
    with pytest.raises(eb.BuilderError, match="manifest"):
        eb.copy_board(empty_dir, tmp_path / "out2")


def test_resolve_project_folder_accepts_folder_and_manifest(tmp_path):
    project = tmp_path / "p"
    project.mkdir()
    (project / "p.eprj3").write_text("{}", encoding="utf-8")
    assert eb.resolve_project_folder(project) == project
    assert eb.resolve_project_folder(project / "p.eprj3") == project


# ---------------------------------------------------------------------------
# ERC fingerprinting
# ---------------------------------------------------------------------------


def test_erc_summary_counts_severity_and_rule():
    erc = [
        {"type": "warn", "rule": "CHECKFLOATPIN", "primitives": []},
        {"type": "warn", "rule": "CHECKFLOATPIN", "primitives": []},
        {"type": "error", "rule": "SHORT", "primitives": []},
    ]
    summary = eb.erc_summary(erc)
    assert summary["total"] == 3
    assert summary["by_rule"] == {"warn:CHECKFLOATPIN": 2, "error:SHORT": 1}


def test_erc_signature_ignores_primitive_ids_and_order():
    a = [
        {"type": "warn", "rule": "CHECKFLOATPIN", "primitives": [{"primitiveId": "x"}]},
        {"type": "warn", "rule": "NETOBJECTONGRID", "primitives": [{"primitiveId": "y"}]},
    ]
    b = [
        {"type": "warn", "rule": "NETOBJECTONGRID", "primitives": [{"primitiveId": "z"}]},
        {"type": "warn", "rule": "CHECKFLOATPIN", "primitives": [{"primitiveId": "w"}]},
    ]
    assert eb.erc_signature(a) == eb.erc_signature(b)


def test_erc_signature_detects_a_new_violation():
    a = [{"type": "warn", "rule": "CHECKFLOATPIN"}]
    b = [{"type": "warn", "rule": "CHECKFLOATPIN"}, {"type": "warn", "rule": "ATTRMATCHCODE"}]
    assert eb.erc_signature(a) != eb.erc_signature(b)


def test_erc_summary_marks_an_unavailable_result():
    assert eb.erc_summary({"__unavailable": "boom"})["unavailable"] is True
    assert eb.erc_signature({"__unavailable": "boom"}) == ("unavailable",)


# ---------------------------------------------------------------------------
# In-memory replay (the planner's simulator)
# ---------------------------------------------------------------------------


def test_replay_replace_component_changes_only_the_value(board):
    replayed = eb.replay_ops(
        board,
        [ReplaceComponent(designator="R2", device_name="DEV", expected_value="220kΩ")],
    )
    assert replayed.components["R2"].value == "220kΩ"
    assert replayed.components["R2"].name == "DEV"
    assert replayed.nets == board.nets, "a value change must not touch connectivity"
    assert replayed.pin_to_net == board.pin_to_net


def test_replay_rotation_swaps_the_two_pin_nets(board):
    replayed = eb.replay_ops(board, [SetComponentRotation(designator="D2", rotation=180)])
    assert replayed.net_of(eb.PinRef("D2", "1")) == board.net_of(eb.PinRef("D2", "2"))
    assert replayed.net_of(eb.PinRef("D2", "2")) == board.net_of(eb.PinRef("D2", "1"))


def test_replay_rotation_is_a_noop_for_multi_pin_parts(board):
    replayed = eb.replay_ops(board, [SetComponentRotation(designator="U2", rotation=180)])
    assert replayed.pin_to_net == board.pin_to_net


def test_replay_set_pin_net_splits_the_node(board):
    replayed = eb.replay_ops(
        board,
        [
            SetPinNet(designator="U2", pin="2", net="THR_FB"),
            SetPinNet(designator="R3", pin="1", net="THR_FB"),
        ],
    )
    assert replayed.net_of(eb.PinRef("U2", "2")) == "THR_FB"
    assert replayed.net_of(eb.PinRef("R3", "1")) == "THR_FB"
    assert "THR_FB" in replayed.nets
    assert len(replayed.pins_of_net("THR")) == 3
    assert len(replayed.pins_of_net("THR_FB")) == 2


def test_replay_set_component_property_updates_the_value(board):
    replayed = eb.replay_ops(
        board, [SetComponentProperty(designator="R2", properties={"Value": "47kΩ"})]
    )
    assert replayed.components["R2"].value == "47kΩ"


def test_replay_rename_designator_moves_the_component_and_its_pins(board):
    replayed = eb.replay_ops(board, [RenameDesignator(source="R6", target="A107")])
    assert "R6" not in replayed.components
    assert replayed.components["A107"].value == board.components["R6"].value
    assert replayed.net_of(eb.PinRef("A107", "1")) == board.net_of(eb.PinRef("R6", "1"))
    assert "R6.1" not in {str(pin) for pin in replayed.pins()}


def test_replay_rename_net_moves_every_pin_on_that_net(board):
    replayed = eb.replay_ops(board, [RenameNet(source="SYS", target="VSYS")])
    assert "SYS" not in replayed.nets
    assert set(replayed.pins_of_net("VSYS")) == set(board.pins_of_net("SYS"))


def test_replay_is_a_pure_function(board):
    ops = [
        ReplaceComponent(designator="R2", device_name="DEV", expected_value="220kΩ"),
        SetComponentRotation(designator="D2", rotation=180),
    ]
    first = eb.replay_ops(board, ops)
    second = eb.replay_ops(board, ops)
    assert first.to_dict() == second.to_dict()
    assert board.components["R2"].value == "100kΩ", "the input graph must not be mutated"


def test_replay_add_wire_is_an_assertion_only(board):
    replayed = eb.replay_ops(board, [AddWire(line=(0, 0, 10, 0), net="NEW")])
    assert replayed.pin_to_net == board.pin_to_net


# ---------------------------------------------------------------------------
# Planning against the real board
# ---------------------------------------------------------------------------


def test_plan_faults_plans_every_shipped_fault(board):
    spec = eb.ExamSpec(paper_name="t", fault_ids=PLAYBOOK)
    plans = eb.plan_faults(spec, board)
    assert len(plans) == 3
    assert [plan.error for plan in plans] == [None, None, None]
    assert [plan.fault_id for plan in plans] == list(PLAYBOOK)
    assert all(plan.ops for plan in plans)


def test_plan_faults_reports_target_failures_without_raising(board):
    spec = eb.ExamSpec(
        paper_name="t",
        fault_ids=("PFG-R-VALUE",),
        fault_params={"TimingResistorTamper": {"designator": "R999"}},
    )
    plans = eb.plan_faults(spec, board)
    assert len(plans) == 1
    assert plans[0].error
    assert "R999" in plans[0].error


def test_plan_faults_rejects_an_unknown_fault_id(board):
    spec = eb.ExamSpec(paper_name="t", fault_ids=("PFG-NOPE",))
    with pytest.raises(eb.BuilderError):
        eb.plan_faults(spec, board)


def test_semantic_defaults_point_at_the_555_paper(board):
    assert eb.SEMANTIC_DEFAULTS["TimingResistorTamper"]["designator"] == "R2"
    assert eb.SEMANTIC_DEFAULTS["PolarityReversal"]["designator"] == "D2"
    assert eb.SEMANTIC_DEFAULTS["HiddenNodeSplit"]["node"] == "THR"
    spec = eb.ExamSpec(paper_name="t", fault_ids=PLAYBOOK)
    injectors = [eb._injector_for(spec, fault_id) for fault_id in PLAYBOOK]
    assert isinstance(injectors[0], TimingResistorTamper)
    assert isinstance(injectors[1], PolarityReversal)
    assert isinstance(injectors[2], HiddenNodeSplit)


def test_touched_names_protects_everything_a_fault_depends_on(board):
    spec = eb.ExamSpec(paper_name="t", fault_ids=PLAYBOOK)
    plans = eb.plan_faults(spec, board)
    designators, nets = eb._touched_names(plans)
    # The value fault reads R2; the polarity fault rotates D2; the split moves pins of U2/R3.
    assert {"R2", "D2", "U2", "R3"} <= designators
    # The timing node and the nets the faults touch must never be relabelled.
    assert "THR" in nets
    assert "SYS" in nets


# ---------------------------------------------------------------------------
# Per-fault evidence attribution
# ---------------------------------------------------------------------------


@pytest.fixture()
def planned_evidence(board):
    """Evidence for every fault, produced the way the builder produces it."""
    spec = eb.ExamSpec(paper_name="t", fault_ids=PLAYBOOK)
    plans = eb.plan_faults(spec, board)
    all_ops = [op for plan in plans for op in plan.ops]
    faulty = eb.replay_ops(board, all_ops)
    return {
        "plans": plans,
        "faulty": faulty,
        "evidence": [
            eb._evidence_for(plan, board, faulty, erc_healthy=[], erc_faulty=[])
            for plan in plans
        ],
    }


def test_each_faults_evidence_is_attributed_to_that_fault_only(planned_evidence):
    evidence = {item.fault_id: item for item in planned_evidence["evidence"]}
    value = evidence["PFG-R-VALUE"]
    polarity = evidence["PFG-POLARITY"]
    open_node = evidence["PFG-OPEN-NODE"]

    # The value fault changes exactly one component value and no connectivity.
    assert [change["designator"] for change in value.value_changes] == ["R2"]
    assert value.missing_connections == []
    assert value.extra_connections == []

    # The polarity fault swaps exactly two pins; it has no value change.
    assert polarity.value_changes == []
    assert len(polarity.missing_connections) == len(polarity.extra_connections)
    assert all("D2." in item["a"] or "D2." in item["b"] for item in polarity.missing_connections)

    # The hidden split breaks six pairs and touches no value.
    assert open_node.value_changes == []
    assert len(open_node.missing_connections) == 6
    assert open_node.extra_connections == []
    assert {item["a"] for item in open_node.missing_connections} | {
        item["b"] for item in open_node.missing_connections
    } >= {"U2.2", "R3.1"}


def test_evidence_is_marked_realised_in_the_paper(planned_evidence):
    for item in planned_evidence["evidence"]:
        assert item.stealth["realised_in_paper"] is True
        assert item.stealth["unrealised_projected_differences"] == []


def test_evidence_detects_a_plan_that_the_paper_does_not_realise(board):
    """A plan whose ops never landed must be caught, not silently reported as injected."""
    spec = eb.ExamSpec(paper_name="t", fault_ids=PLAYBOOK)
    plans = eb.plan_faults(spec, board)
    # Pretend the paper only received the value fault.
    partial = eb.replay_ops(board, plans[0].ops)
    polarity_evidence = eb._evidence_for(plans[1], board, partial, erc_healthy=[], erc_faulty=[])
    assert polarity_evidence.stealth["realised_in_paper"] is False
    assert polarity_evidence.stealth["unrealised_projected_differences"]


def test_evidence_erc_visibility_flips_only_on_a_new_violation(board, planned_evidence):
    value = planned_evidence["evidence"][0]
    baseline = [{"type": "warn", "rule": "CHECKFLOATPIN"}]
    assert value.stealth["visible_to_erc"] is False
    same = eb._evidence_for(
        planned_evidence["plans"][0], board, planned_evidence["faulty"],
        erc_healthy=baseline, erc_faulty=list(baseline),
    )
    assert same.stealth["erc_identical"] is True
    worse = eb._evidence_for(
        planned_evidence["plans"][0], board, planned_evidence["faulty"],
        erc_healthy=baseline,
        erc_faulty=[*baseline, {"type": "warn", "rule": "ATTRMATCHCODE"}],
    )
    assert worse.visible_to_erc is True


# ---------------------------------------------------------------------------
# Standard answers
# ---------------------------------------------------------------------------


def test_standard_answer_for_the_value_fault_records_the_tolerance_rule(board):
    spec = eb.ExamSpec(paper_name="t", fault_ids=("PFG-R-VALUE",))
    plan = eb.plan_faults(spec, board)[0]
    answer = eb._stand_answer(plan, board, tolerance=0.10)
    rule = answer.value_tolerance["R2"]
    assert rule["kind"] == "resistance"
    assert rule["nominal_ohms"] == pytest.approx(100_000.0)
    assert rule["nominal_text"] == "100kΩ"
    assert rule["accepted_relative_band"] == pytest.approx(0.10)
    assert rule["injected_text"] == "220kΩ"
    assert rule["injected_device"] == TimingResistorTamper.DEFAULT_DEVICE_NAME
    # The band must reject the actual tamper and accept a normal E24 neighbour.
    assert abs(220_000 - 100_000) / 100_000 > rule["accepted_relative_band"]
    assert abs(95_300 - 100_000) / 100_000 < rule["accepted_relative_band"]
    assert answer.repair_ops[0]["kind"] == "setComponentProperty"
    # The expected map also covers the timer pins the fault's timing node is observed through,
    # so a student cannot "fix" the value while silently disconnecting the timer.
    assert answer.expected_pin_nets["R2.1"] == "THR"
    assert answer.expected_pin_nets["R2.2"] == "SYS"
    assert answer.expected_pin_nets["U2.2"] == "THR"


def test_standard_answer_for_polarity_offers_two_equivalent_repairs(board):
    spec = eb.ExamSpec(paper_name="t", fault_ids=("PFG-POLARITY",))
    plan = eb.plan_faults(spec, board)[0]
    answer = eb._stand_answer(plan, board)
    kinds = [op["kind"] for op in answer.repair_ops]
    assert kinds == ["setComponentRotation", "setPinNet", "setPinNet"]
    assert answer.expected_pin_nets == {"D2.1": "SYS", "D2.2": "LEDN"}
    assert answer.expected_rotations == {"D2": 0.0}
    assert any("equivalent repair" in note for note in answer.notes)


def test_standard_answer_for_the_open_fault_lists_both_stubs(board):
    spec = eb.ExamSpec(paper_name="t", fault_ids=("PFG-OPEN-NODE",))
    plan = eb.plan_faults(spec, board)[0]
    answer = eb._stand_answer(plan, board)
    repairs = {(op["designator"], op["pin"]) for op in answer.repair_ops}
    assert repairs == {("U2", "2"), ("R3", "1")}
    assert {op["net"] for op in answer.repair_ops} == {"THR"}
    assert answer.expected_pin_nets["U2.2"] == "THR"
    assert answer.expected_pin_nets["R3.1"] == "THR"


# ---------------------------------------------------------------------------
# Gates
# ---------------------------------------------------------------------------


def test_expected_delta_matches_the_replayed_plan(board):
    spec = eb.ExamSpec(paper_name="t", fault_ids=PLAYBOOK)
    plans = eb.plan_faults(spec, board)
    expected = eb._expected_delta(plans, board)
    actual = eb.replay_ops(board, [op for plan in plans for op in plan.ops])
    report = compare_pin_net_pairs(actual, board)
    assert len(expected["missing_connections"]) == len(report.missing_connections)
    assert len(expected["extra_connections"]) == len(report.extra_connections)
    assert [item["designator"] for item in expected["value_changes"]] == ["R2"]
    assert not eb._only_expected_delta(board, actual, expected)


def test_only_expected_delta_flags_an_unplanned_change(board):
    spec = eb.ExamSpec(paper_name="t", fault_ids=("PFG-R-VALUE",))
    plans = eb.plan_faults(spec, board)
    expected = eb._expected_delta(plans, board)
    planned_only = eb.replay_ops(board, [op for plan in plans for op in plan.ops])
    assert not eb._only_expected_delta(board, planned_only, expected)

    # Add a break the plan never mentions: the gate must name it.
    extra_break = eb.replay_ops(
        planned_only, [SetPinNet(designator="U2", pin="2", net="UNPLANNED")]
    )
    problems = eb._only_expected_delta(board, extra_break, expected)
    assert problems
    assert any("missing-connection delta differs" in item for item in problems)


def test_only_expected_delta_flags_an_unplanned_value_change(board):
    spec = eb.ExamSpec(paper_name="t", fault_ids=("PFG-R-VALUE",))
    plans = eb.plan_faults(spec, board)
    expected = eb._expected_delta(plans, board)
    tampered = eb.replay_ops(
        board,
        [
            *[op for plan in plans for op in plan.ops],
            ReplaceComponent(designator="R3", device_name="DEV", expected_value="1kΩ"),
        ],
    )
    problems = eb._only_expected_delta(board, tampered, expected)
    assert any("value delta differs" in item for item in problems)


def test_only_expected_delta_flags_a_component_count_change(board):
    expected = eb._expected_delta([], board)
    from eda_core.netlist import ComponentInfo

    components = dict(board.components)
    components["NEW1"] = ComponentInfo(
        designator="NEW1", name="extra", value="1kΩ", pins={"1": "1", "2": "2"}
    )
    mutated = NetlistGraph(
        components=components, nets=board.nets, pin_to_net=board.pin_to_net
    )
    problems = eb._only_expected_delta(board, mutated, expected)
    assert any("component count drifted" in item for item in problems)


def test_netlist_diff_reports_f1_and_counts(board):
    replayed = eb.replay_ops(board, [SetComponentRotation(designator="D2", rotation=180)])
    diff = eb.netlist_diff(replayed, board)
    assert 0.0 < diff["f1"] < 1.0
    assert diff["component_count"] == {"a": 26, "b": 26}
    assert diff["value_changes"] == []


# ---------------------------------------------------------------------------
# Normalisation of label-only perturbations
# ---------------------------------------------------------------------------


def test_normalize_labels_undoes_an_aliased_designator(board):
    ops = build_perturbation_ops(board, seed=7, designator_count=2)
    replayed = eb.replay_ops(board, ops)
    aliases = {op.source: op.target for op in ops}
    normalized = eb.normalize_labels(replayed, designator_aliases=aliases)
    assert set(normalized.components) == set(board.components)
    assert normalized.nets == board.nets
    assert is_topologically_equivalent(normalized, board)


def test_normalize_labels_is_a_noop_without_aliases(board):
    assert eb.normalize_labels(board) is board


def test_normalize_labels_can_also_undo_net_aliases(board):
    replayed = eb.replay_ops(board, [RenameNet(source="SYS", target="VSYS")])
    normalized = eb.normalize_labels(replayed, net_aliases={"SYS": "VSYS"})
    assert normalized.nets == board.nets


# ---------------------------------------------------------------------------
# Spec defaults
# ---------------------------------------------------------------------------


def test_exam_spec_paths_and_answer_key_schema():
    spec = eb.ExamSpec(paper_name="paper-x")
    assert spec.work_dir().name == eb.DEFAULT_WORK_SUBDIR
    assert spec.paper_dir().name == "paper-x"
    assert spec.strip_pcb is False
    assert eb.ANSWER_KEY_SCHEMA == "pcb-fault-gym/exam-key@1"
    assert eb.DEFAULT_BASE_BOARD.endswith("呼吸灯板-555.eprj3")


def test_strip_pcb_documents_removes_pcb_dirs_and_clears_manifest(tmp_path):
    proj = tmp_path / "exam-demo"
    (proj / "sch" / "Schematic1").mkdir(parents=True)
    (proj / "sch" / "Schematic1" / "P1.esch2").write_text("{}", encoding="utf-8")
    (proj / "pcb").mkdir()
    (proj / "pcb" / "PCB1.epcb2").write_text("healthy pcb", encoding="utf-8")
    (proj / "panel").mkdir()
    (proj / "panel" / "Panel1.epan2").write_text("panel", encoding="utf-8")
    (proj / "export").mkdir()
    (proj / "export" / "old.zip").write_bytes(b"zip")
    manifest = proj / "exam-demo.eprj3"
    manifest.write_text(
        json.dumps(
            {
                "name": "exam-demo",
                "pcb_count": 2,
                "profile": {
                    "schematics": {"s1": {"name": "Schematic1"}},
                    "pcbs": {"p1": {"title": "PCB1"}},
                    "panels": {"pn1": {"title": "Panel1"}},
                },
            }
        ),
        encoding="utf-8",
    )

    info = eb.strip_pcb_documents(proj)
    assert info["stripped"] is True
    assert set(info["removed_dirs"]) == {"pcb", "panel", "export"}
    assert info["cleared_pcbs"] == 1
    assert info["cleared_panels"] == 1
    assert not (proj / "pcb").exists()
    assert not (proj / "panel").exists()
    assert not (proj / "export").exists()
    assert (proj / "sch" / "Schematic1" / "P1.esch2").exists()
    updated = json.loads(manifest.read_text(encoding="utf-8"))
    assert updated["pcb_count"] == 0
    assert updated["profile"]["pcbs"] == {}
    assert updated["profile"]["panels"] == {}
    assert updated["profile"]["schematics"] == {"s1": {"name": "Schematic1"}}