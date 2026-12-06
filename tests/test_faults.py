"""Unit tests for the fault library: value parsing, plugin registry, plans, impact proofs.

Everything here is offline: faults are *planners*, so their behaviour can be asserted against a
real captured netlist without touching the editor.
"""

from __future__ import annotations

import json

import pytest

from eda_core.netlist import PinRef

from pcb_fault_gym.faults import (
    FAULT_ID_PREFIX,
    FAULT_REGISTRY,
    PLAYBOOK,
    AddWire,
    FaultInjector,
    FaultTargetError,
    HiddenNodeSplit,
    PolarityReversal,
    ReplaceComponent,
    RenameDesignator,
    RenameNet,
    SetComponentProperty,
    SetComponentRotation,
    SetPinNet,
    TimingResistorTamper,
    build_perturbation_ops,
    format_farads,
    format_ohms,
    get_injector,
    list_faults,
    load_plugin_modules,
    op_from_dict,
    parse_engineering_value,
    parse_farads,
    parse_ohms,
    register_fault,
    resistor_current,
    timing_branch_metrics,
)


# ---------------------------------------------------------------------------
# Value parsing
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("100kΩ", 100_000.0),
        ("100k", 100_000.0),
        ("1kΩ", 1_000.0),
        ("1.2kΩ", 1_200.0),
        ("2.4kΩ", 2_400.0),
        ("5.1kΩ", 5_100.0),
        ("22kΩ", 22_000.0),
        ("220kΩ", 220_000.0),
        ("1MΩ", 1_000_000.0),
        ("4M7", 4_700_000.0),
        ("2k2", 2_200.0),
        ("0.1Ω", 0.1),
        ("4.7R", 4.7),
        ("1e3", 1_000.0),
        ("1uF", 1e-06),
        ("10nF", 1e-08),
        ("100nF", 1e-07),
        ("4.7uF", 4.7e-06),
        ("100 pF", 1e-10),
    ],
)
def test_parse_engineering_value_accepts_eda_spellings(text, expected):
    value = parse_engineering_value(text)
    assert value == pytest.approx(expected, rel=1e-9)


@pytest.mark.parametrize("text", [None, "", "   ", "opamp", "--", "kΩ", "±1%"])
def test_parse_engineering_value_rejects_non_values(text):
    assert parse_engineering_value(text) is None


def test_parse_ohms_ignores_capacitors_and_labels():
    assert parse_ohms("1uF") is None
    assert parse_ohms("10nF") is None
    assert parse_ohms("100nF") is None
    assert parse_ohms("片式发光二极管") is None
    assert parse_ohms("100kΩ") == 100_000.0


def test_parse_farads_ignores_resistors():
    assert parse_farads("100kΩ") is None
    assert parse_farads("1uF") == pytest.approx(1e-06)
    assert parse_farads("10nF") == pytest.approx(1e-08)


def test_format_helpers_round_trip_through_the_parsers():
    for ohms in (1_000.0, 1_200.0, 2_400.0, 22_000.0, 100_000.0, 1_000_000.0):
        assert parse_ohms(format_ohms(ohms)) == pytest.approx(ohms, rel=1e-9)
    for farads in (1e-06, 1e-07, 1e-08, 1e-10):
        assert parse_farads(format_farads(farads)) == pytest.approx(farads, rel=1e-6)


# ---------------------------------------------------------------------------
# Plugin registry
# ---------------------------------------------------------------------------


def test_three_shipped_faults_are_registered():
    rows = list_faults()
    ids = [row["fault_id"] for row in rows]
    assert ids == sorted(ids), "list_faults must be deterministic (sorted by id)"
    assert set(PLAYBOOK) <= set(ids)
    assert len(PLAYBOOK) == 3
    categories = {row["fault_id"]: row["category"] for row in rows}
    assert categories["PFG-R-VALUE"] == "value-tamper"
    assert categories["PFG-POLARITY"] == "polarity"
    assert categories["PFG-OPEN-NODE"] == "open"


def test_the_default_paper_weights_sum_to_a_hundred_points():
    """The *shipped three-fault paper* is a 100-point paper; the registry total is not.

    Summing the whole registry only worked while the library happened to hold exactly those three
    faults.  A paper's weighting is a property of the paper (``PLAYBOOK``), not of every fault the
    gym knows about, so the sum is taken over the playbook's ids.
    """
    total = sum(FAULT_REGISTRY[fault_id].weight for fault_id in PLAYBOOK)
    assert total == pytest.approx(100.0)


def test_every_registered_fault_carries_a_positive_weight():
    for fault_id, injector in FAULT_REGISTRY.items():
        assert 0 < injector.weight <= 100, fault_id


def test_every_fault_id_is_prefixed_and_described():
    for fault_id, injector in FAULT_REGISTRY.items():
        assert fault_id.startswith(FAULT_ID_PREFIX)
        assert injector.title
        assert injector.symptom, "every fault needs student-facing symptom wording"
        assert injector.concealment, "every fault must document how it hides"
        assert injector.weight > 0


def test_get_injector_unknown_id_raises():
    with pytest.raises(KeyError):
        get_injector("PFG-DOES-NOT-EXIST")


def test_get_injector_with_params_constructs_a_configured_instance():
    injector = get_injector("PFG-R-VALUE", designator="R2", tamper_factor=3.0)
    assert isinstance(injector, TimingResistorTamper)
    assert injector.tamper_factor == 3.0


def test_register_fault_rejects_bad_ids_and_duplicates():
    class NoId(FaultInjector):
        def plan(self, board):  # pragma: no cover - never called
            return []

    with pytest.raises(ValueError):
        register_fault(NoId)

    class BadPrefix(FaultInjector):
        fault_id = "NOPE-1"

        def plan(self, board):  # pragma: no cover
            return []

    with pytest.raises(ValueError):
        register_fault(BadPrefix)

    frozen = json.dumps(list_faults())
    # Re-registering the same class is a harmless no-op (module reloads do it); an id changing
    # hands to a different class is the failure that is checked separately below.
    register_fault(TimingResistorTamper)
    assert json.dumps(list_faults()) == frozen


def test_register_fault_rejects_an_id_already_owned_by_another_class():
    class Impostor(FaultInjector):
        fault_id = TimingResistorTamper.fault_id

        def plan(self, board):  # pragma: no cover
            return []

    with pytest.raises(ValueError):
        register_fault(Impostor)


def test_new_fault_can_be_plugged_in_without_touching_builder_or_grader(board):
    """The extension contract: a third-party injector only implements ``plan``/``impact``."""

    @register_fault
    class DocExampleOpen(FaultInjector):
        fault_id = FAULT_ID_PREFIX + "DOC-EXAMPLE"
        category = "documentation-example"
        title = "Documentation example fault"
        weight = 5.0
        symptom = "used only to prove the plugin interface is open"
        concealment = "not injected anywhere; documented as an extension example"

        def plan(self, board):
            return [AddWire(line=(0.0, 0.0, 10.0, 0.0), net="PFG_EXAMPLE")]

        def impact(self, board):
            return {"kind": "example", "observable": "a wire is added"}

    try:
        injector = get_injector("PFG-DOC-EXAMPLE")
        assert isinstance(injector, DocExampleOpen)
        # It plans against the real board without needing editor access.
        ops = injector.plan(board)
        assert ops and ops[0].kind == "addWire"
        assert injector.impact(board)["kind"] == "example"
    finally:
        FAULT_REGISTRY.pop("PFG-DOC-EXAMPLE", None)


def test_load_plugin_modules_imports_by_path(tmp_path):
    module = tmp_path / "extra_faults.py"
    module.write_text(
        "from pcb_fault_gym.faults import FAULT_ID_PREFIX, FaultInjector, register_fault\n"
        "\n"
        "@register_fault\n"
        "class ExtraFault(FaultInjector):\n"
        f"    fault_id = {FAULT_ID_PREFIX + 'EXTRA'!r}\n"
        "    category = 'extension'\n"
        "    title = 'Extra fault loaded from a module'\n"
        "    weight = 1.0\n"
        "    symptom = 'extension test fault'\n"
        "    concealment = 'n/a'\n"
        "    def plan(self, board):\n"
        "        return []\n",
        encoding="utf-8",
    )
    import sys

    sys.path.insert(0, str(tmp_path))
    try:
        assert "PFG-EXTRA" not in FAULT_REGISTRY
        load_plugin_modules(["extra_faults"])
        assert "PFG-EXTRA" in FAULT_REGISTRY
    finally:
        FAULT_REGISTRY.pop("PFG-EXTRA", None)
        sys.path.remove(str(tmp_path))
        sys.modules.pop("extra_faults", None)


# ---------------------------------------------------------------------------
# Op serialisation
# ---------------------------------------------------------------------------


def test_every_op_round_trips_through_json():
    examples = [
        SetComponentProperty(designator="R2", properties={"Value": "220kΩ"}),
        SetComponentRotation(designator="D2", rotation=180.0),
        SetPinNet(designator="U2", pin="2", net="THR_SPLIT"),
        AddWire(line=(1.0, 2.0, 3.0, 4.0), net="THR"),
        RenameNet(source="SYS", target="VSYS"),
        RenameDesignator(source="R6", target="A107"),
        ReplaceComponent(designator="R2", device_name="0402WGF2203TCE", expected_value="220kΩ"),
    ]
    for op in examples:
        payload = json.loads(json.dumps(op.to_dict()))
        rebuilt = op_from_dict(payload)
        assert rebuilt == op
        assert rebuilt.describe()


def test_op_from_dict_rejects_unknown_kind():
    with pytest.raises(ValueError):
        op_from_dict({"kind": "deleteEverything"})


# ---------------------------------------------------------------------------
# Fault 1 — resistor value tamper
# ---------------------------------------------------------------------------


def test_resistor_tamper_plans_a_real_part_swap_not_a_property_edit(board):
    injector = TimingResistorTamper(designator="R2")
    ops = injector.plan(board)
    assert len(ops) == 1
    op = ops[0]
    # Measured on 4.1.126: editing the Value text alone makes the editor's ERC report
    # ATTRMATCHCODE, because the symbol's library value then disagrees with the property. A real
    # part swap keeps the component internally consistent, and ERC stays silent.
    assert isinstance(op, ReplaceComponent), "the value fault must swap a real part"
    assert op.designator == "R2"
    assert op.device_name == TimingResistorTamper.DEFAULT_DEVICE_NAME
    assert parse_ohms(op.expected_value) == pytest.approx(100_000.0 * 2.2)


def test_resistor_tamper_impact_proves_the_timing_change(board):
    injector = TimingResistorTamper(designator="R2")
    impact = injector.impact(board)
    assert impact["kind"] == "component_value"
    assert impact["healthy"]["ohms"] == pytest.approx(100_000.0)
    assert impact["faulted"]["ohms"] == pytest.approx(220_000.0)
    assert impact["value_change"]["relative_pct"] == pytest.approx(120.0)
    # The 555 timing node contains C1 (1 µF), so the branch must name it.
    branch = impact["branch"]
    assert {branch["net_a"], branch["net_b"]} == {"THR", "SYS"}
    caps = {cap["designator"] for cap in branch["capacitors_on_net_a"]}
    assert "C1" in caps
    # A resistor is the only changed element in a fixed RC network, so the period scales by
    # exactly the resistance ratio.
    assert impact["period_scale"] == pytest.approx(2.2)
    assert impact["frequency_scale"] == pytest.approx(1 / 2.2, rel=1e-5)
    assert impact["frequency_change"]["relative_pct"] == pytest.approx(-54.5454545, rel=1e-6)
    assert impact["rc_time_constants"]["net_a"]["healthy_s"] == pytest.approx(0.1)
    assert impact["rc_time_constants"]["net_a"]["faulted_s"] == pytest.approx(0.22)
    assert "THR" in impact["observable"]
    assert "220" in impact["observable"] or "x2.20" in impact["observable"]


def test_resistor_tamper_fails_fast_when_the_board_lacks_the_part(board):
    with pytest.raises(FaultTargetError):
        TimingResistorTamper(designator="R999").plan(board)


def test_resistor_tamper_raises_when_the_named_net_is_wrong(board):
    with pytest.raises(FaultTargetError):
        TimingResistorTamper(designator="R6", keep_net="SYS").plan(board)


def test_timing_branch_metrics_reads_values_from_the_netlist(board):
    metrics = timing_branch_metrics(board, "R2")
    assert metrics["resistor"] == "R2"
    assert metrics["capacitance_on_net_a_f"] == pytest.approx(1e-06)
    assert metrics["net_a"] != metrics["net_b"]


def test_timing_branch_metrics_rejects_non_resistors(board):
    with pytest.raises(FaultTargetError):
        timing_branch_metrics(board, "C1")


# ---------------------------------------------------------------------------
# Fault 2 — polarity
# ---------------------------------------------------------------------------


def test_polarity_reversal_rotates_a_two_pin_part(board):
    injector = PolarityReversal(designator="D2")
    ops = injector.plan(board)
    assert len(ops) == 1
    assert isinstance(ops[0], SetComponentRotation)
    assert ops[0].designator == "D2"
    assert ops[0].rotation == 180.0


def test_polarity_impact_proves_the_pin_swap(board):
    injector = PolarityReversal(designator="D2")
    impact = injector.impact(board)
    assert impact["kind"] == "pin_swap"
    before = impact["pin_net_healthy"]
    after = impact["pin_net_faulted"]
    assert before["1"] == after["2"]
    assert before["2"] == after["1"]
    assert sorted(before.values()) == ["LEDN", "SYS"]
    proof = " ".join(impact["netlist_change_proof"])
    assert "D2.1" in proof and "D2.2" in proof
    # Forward-current proof: R1 is 1 kΩ, so (5 V - 2 V) / 1 kΩ = 3 mA healthy, 0 mA reversed.
    assert impact["current"]["healthy_forward_current_ma"] == pytest.approx(3.0)
    assert impact["current"]["faulted_forward_current_ma"] == 0.0
    assert impact["current"]["current_change_pct"] == -100.0


def test_polarity_reversal_rejects_non_two_pin_parts(board):
    with pytest.raises(FaultTargetError):
        PolarityReversal(designator="U2").plan(board)


def test_polarity_reversal_rejects_parts_on_one_net(board):
    # R11 has both pins on UVOUT on this board, so reversing it would be a no-op.
    with pytest.raises(FaultTargetError):
        PolarityReversal(designator="R11").plan(board)


def test_resistor_current_is_clamped_at_zero():
    assert resistor_current(1000.0, voltage_across_v=5.0, forward_voltage_v=2.0) == pytest.approx(3e-3)
    assert resistor_current(1000.0, voltage_across_v=1.0, forward_voltage_v=2.0) == 0.0
    with pytest.raises(ValueError):
        resistor_current(0.0, voltage_across_v=1.0)


# ---------------------------------------------------------------------------
# Fault 3 — hidden node split
# ---------------------------------------------------------------------------


def test_hidden_node_split_renames_the_expected_stubs(board):
    injector = HiddenNodeSplit()
    ops = injector.plan(board)
    assert [op.kind for op in ops] == ["setPinNet", "setPinNet"]
    assert {(op.designator, op.pin) for op in ops} == {("U2", "2"), ("R3", "1")}
    assert {op.net for op in ops} == {"THR_SPLIT"}
    assert board.net_of(PinRef("U2", "2")) == "THR"
    assert board.net_of(PinRef("R3", "1")) == "THR"


def test_hidden_node_split_impact_counts_the_lost_connections(board):
    injector = HiddenNodeSplit()
    impact = injector.impact(board)
    assert impact["kind"] == "net_split"
    assert impact["node"] == "THR"
    assert impact["split_name"] == "THR_SPLIT"
    healthy_members = set(impact["faulted_net_members"]["THR"]) | set(
        impact["faulted_net_members"]["THR_SPLIT"]
    )
    assert healthy_members == set(impact["healthy_net_members"])
    assert impact["connections_lost"] == len(impact["netlist_missing_connection_proof"])
    # 2 moved pins x 3 staying pins = 6 broken pin pairs.
    assert impact["connections_lost"] == 6


def test_hidden_node_split_rejects_unknown_node(board):
    with pytest.raises(FaultTargetError):
        HiddenNodeSplit(node="NO_SUCH_NET").plan(board)


def test_hidden_node_split_rejects_a_split_name_equal_to_the_node(board):
    with pytest.raises(FaultTargetError):
        HiddenNodeSplit(node="THR", split_name="THR").plan(board)


def test_hidden_node_split_rejects_pins_not_on_the_node(board):
    with pytest.raises(FaultTargetError):
        HiddenNodeSplit(node="THR", splitters=[("U2", "3")]).plan(board)


def test_hidden_node_split_rejects_moving_every_member(board):
    members = [
        (pin.designator, pin.pin) for pin in sorted(board.pins_of_net("THR"))
    ]
    with pytest.raises(FaultTargetError):
        HiddenNodeSplit(node="THR", splitters=members).plan(board)


# ---------------------------------------------------------------------------
# Anti-copy perturbation
# ---------------------------------------------------------------------------


def test_perturbation_is_deterministic_for_a_seed(board):
    first = build_perturbation_ops(board, seed=7, designator_count=2)
    second = build_perturbation_ops(board, seed=7, designator_count=2)
    assert [op.to_dict() for op in first] == [op.to_dict() for op in second]
    assert first


def test_perturbation_differs_across_seeds(board):
    first = build_perturbation_ops(board, seed=7, designator_count=2)
    second = build_perturbation_ops(board, seed=11, designator_count=2)
    assert [op.source for op in first] != [op.source for op in second]


def test_perturbation_only_renames_designators(board):
    ops = build_perturbation_ops(board, seed=3, designator_count=3)
    assert ops
    assert all(isinstance(op, RenameDesignator) for op in ops)
    # Net renaming is deliberately absent: the editor's net names are the connectivity relation, so
    # relabelling them changes the circuit (measured on the real board).
    assert not any(isinstance(op, RenameNet) for op in ops)


def test_perturbation_respects_exclusions_and_never_collides(board):
    ops = build_perturbation_ops(
        board,
        seed=5,
        designator_count=3,
        exclude_designators=["R2", "D2", "U2", "R3"],
    )
    sources = {op.source for op in ops}
    assert not sources & {"R2", "D2", "U2", "R3"}
    targets = {op.target for op in ops}
    assert not (targets & set(board.components)), "a perturbation target must not already exist"
    assert len(targets) == len(ops)


def test_perturbation_plan_replays_to_an_equivalent_board(board):
    from pcb_fault_gym.exam_builder import normalize_labels, replay_ops

    ops = build_perturbation_ops(board, seed=7, designator_count=2)
    replayed = replay_ops(board, ops)
    assert set(replayed.components) != set(board.components)
    aliases = {op.source: op.target for op in ops}
    normalized = normalize_labels(replayed, designator_aliases=aliases)
    assert normalized.nets == board.nets
    assert set(normalized.components) == set(board.components)


def test_perturbation_is_empty_when_everything_is_excluded(board):
    assert (
        build_perturbation_ops(
            board, seed=1, designator_count=5, exclude_designators=list(board.components)
        )
        == []
    )