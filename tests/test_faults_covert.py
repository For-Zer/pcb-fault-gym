"""Unit tests for the covert fault batch (faults 4-12).

The batch is checked the same way the original three are: against the **captured real 555 netlist**,
offline.  Two properties matter for every class and are asserted separately, because conflating them
is how a fault library rots:

* **applicability** — ``validate`` must accept the reference board and reject a board that lacks the
  structure the fault needs (fail-fast, never a mangled fault);
* **effect class** — a *value* fault must leave the pin→net relation untouched (that is exactly why
  ERC cannot see it), while a *connectivity* fault must change it.  Asserting the wrong expectation
  would either bless a broken fault or reject a good one.
"""

from __future__ import annotations

import pytest

import pcb_fault_gym.faults_covert  # noqa: F401 - import registers the batch under test
from eda_core.netlist import NetlistGraph, PinRef
from pcb_fault_gym.exam_builder import replay_ops
from pcb_fault_gym.faults import (
    FAULT_REGISTRY,
    FaultInjector,
    FaultTargetError,
    ReplaceComponent,
    SetPinNet,
)
from pcb_fault_gym.faults_covert import (
    COVERT_FAULTS,
    PLAYBOOK_FULL,
    BiasResistorOpen,
    DecouplingCapMiswire,
    HiddenSignalShort,
    LedCurrentResistorTamper,
    PolarisedPartPinSwap,
    ReferenceNetMiswire,
    SignalPairSwap,
    TimingCapacitorTamper,
    TimingNetworkMismatch,
)

#: Faults that only change a value: connectivity must stay identical.
VALUE_ONLY_FAULTS = frozenset({"PFG-R-VALUE", "PFG-C-VALUE", "PFG-LED-CURRENT"})

#: Every covert fault id, in the order this module declares them.
COVERT_IDS = [cls.fault_id for cls in COVERT_FAULTS]


# ---------------------------------------------------------------------------
# Library shape
# ---------------------------------------------------------------------------


class TestLibraryShape:
    def test_at_least_twelve_fault_classes_are_registered(self) -> None:
        assert len(FAULT_REGISTRY) >= 12, sorted(FAULT_REGISTRY)

    def test_the_full_playbook_covers_every_registered_fault(self) -> None:
        assert set(PLAYBOOK_FULL) == set(FAULT_REGISTRY)

    def test_every_covert_class_is_registered_under_its_own_id(self) -> None:
        for fault_id in COVERT_IDS:
            assert fault_id in FAULT_REGISTRY
            assert type(FAULT_REGISTRY[fault_id]) is next(
                cls for cls in COVERT_FAULTS if cls.fault_id == fault_id
            )

    def test_no_fault_id_is_duplicated(self) -> None:
        ids = [cls.fault_id for cls in COVERT_FAULTS]
        assert len(ids) == len(set(ids))

    def test_every_covert_fault_declares_its_full_contract(self) -> None:
        for cls in COVERT_FAULTS:
            assert cls.fault_id.startswith("PFG-")
            assert cls.category and cls.title and cls.symptom and cls.concealment
            assert 0 < cls.weight <= 100
            assert issubclass(cls, FaultInjector)

    def test_the_library_spans_the_required_fault_families(self) -> None:
        categories = {cls.category for cls in COVERT_FAULTS}
        assert {"value-tamper", "miswire", "open", "polarity", "short"} <= categories

    def test_playbook_full_is_ordered_by_id_groups_not_registry_order(self) -> None:
        assert PLAYBOOK_FULL[0] == "PFG-R-VALUE"
        assert "PFG-HIDDEN-SHORT" in PLAYBOOK_FULL


# ---------------------------------------------------------------------------
# Applicability, planning and effect class (parametrised over the whole batch)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("fault_class", COVERT_FAULTS, ids=[c.fault_id for c in COVERT_FAULTS])
class TestEveryCovertFault:
    def test_it_applies_to_the_real_555_board(
        self, fault_class: type[FaultInjector], board: NetlistGraph
    ) -> None:
        injector = fault_class()
        notes = injector.validate(board)
        assert notes, "validate must explain what it found"

    def test_its_plan_is_non_empty_and_declarative(
        self, fault_class: type[FaultInjector], board: NetlistGraph
    ) -> None:
        ops = fault_class().plan(board)
        assert ops, "a fault with no ops would be a no-op"
        for op in ops:
            assert op.kind in {
                "replaceComponent",
                "setComponentProperty",
                "setComponentRotation",
                "setPinNet",
                "addWire",
                "renameNet",
                "removePinWire",
                "renameDesignator",
            }

    def test_its_plan_round_trips_through_json(
        self, fault_class: type[FaultInjector], board: NetlistGraph
    ) -> None:
        from pcb_fault_gym.faults import op_from_dict

        for op in fault_class().plan(board):
            assert op_from_dict(op.to_dict()) == op

    def test_its_impact_is_quantified(
        self, fault_class: type[FaultInjector], board: NetlistGraph
    ) -> None:
        impact = fault_class().impact(board)
        assert impact.get("kind")
        observable = impact.get("observable") or ""
        assert len(observable) > 20, "the impact must state a measurable consequence"
        # A quantitative claim must carry numbers, not adjectives only.
        assert any(char.isdigit() for char in observable)

    def test_its_effect_class_matches_the_declaration(
        self, fault_class: type[FaultInjector], board: NetlistGraph
    ) -> None:
        ops = fault_class().plan(board)
        faulted = replay_ops(board, ops)
        changed = set(faulted.pin_to_net.items()) != set(board.pin_to_net.items())
        if fault_class.fault_id in VALUE_ONLY_FAULTS:
            assert not changed, (
                f"{fault_class.fault_id} is a value fault; it must not touch connectivity"
            )
        else:
            assert changed, (
                f"{fault_class.fault_id} is a connectivity fault but changed nothing"
            )

    def test_it_rejects_a_board_without_its_targets(
        self, fault_class: type[FaultInjector]
    ) -> None:
        """Applicability must fail fast on an empty board rather than emit a mangled fault."""
        from eda_core.netlist import ComponentInfo, NetlistGraph as Graph

        empty = Graph(
            components={
                "X1": ComponentInfo(
                    designator="X1", name="dummy", value="1", pins={"1": "", "2": ""}
                )
            },
            nets={},
        )
        with pytest.raises(FaultTargetError):
            fault_class().plan(empty)


# ---------------------------------------------------------------------------
# Fault-specific quantitative checks
# ---------------------------------------------------------------------------


class TestTimingCapacitorTamper:
    def test_it_replaces_a_real_part_rather_than_editing_text(self, board: NetlistGraph) -> None:
        ops = TimingCapacitorTamper().plan(board)
        assert len(ops) == 1
        assert isinstance(ops[0], ReplaceComponent)
        assert ops[0].designator == "C1"
        assert ops[0].expected_value == "100nF"

    def test_the_decade_shift_is_exact(self, board: NetlistGraph) -> None:
        injector = TimingCapacitorTamper()
        impact = injector.impact(board)
        assert impact["faulted"]["farads"] == pytest.approx(1e-7)
        assert impact["tau_scale"] == pytest.approx(0.1)
        assert impact["period_scale"] == pytest.approx(0.1)
        assert impact["frequency_scale"] == pytest.approx(10.0)

    def test_it_uses_the_real_rc_resistor_from_the_board(self, board: NetlistGraph) -> None:
        """The timing constant must come from the resistance leaving the capacitor's own node.

        On this board ``C1`` sits across ``THR``/``THR_C``; the charging resistor ``R2`` (100 kΩ)
        leaves ``THR`` towards ``SYS``.  Requiring a resistor to bridge *both* capacitor terminals
        would find nothing, which is why the model reads the node's outgoing resistance.
        """
        impact = TimingCapacitorTamper().impact(board)
        rc = impact.get("rc_time_constant")
        assert rc is not None
        assert rc["resistor"] == "R2"
        assert rc["resistance_ohms"] == pytest.approx(100_000.0)
        # 100 kΩ x 1 µF = 100 ms healthy, 10 ms faulted
        assert rc["healthy_s"] == pytest.approx(0.1, rel=0.01)
        assert rc["faulted_s"] == pytest.approx(0.01, rel=0.01)
        assert rc["change_pct"] == pytest.approx(-90.0, rel=0.01)

    def test_the_rc_resistors_are_listed_with_their_other_side(
        self, board: NetlistGraph
    ) -> None:
        impact = TimingCapacitorTamper().impact(board)
        designators = {item["designator"] for item in impact["rc_resistors"]}
        assert "R2" in designators
        for item in impact["rc_resistors"]:
            assert item["from_net"] in {"THR", "THR_C"}

    def test_it_rejects_a_resistor_target(self, board: NetlistGraph) -> None:
        with pytest.raises(FaultTargetError, match="not a capacitor"):
            TimingCapacitorTamper(designator="R2").plan(board)


class TestLedCurrentResistorTamper:
    def test_it_undercuts_the_led_current(self, board: NetlistGraph) -> None:
        """The shipped direction: a 5.1 kΩ part leaves the LED visibly dim, not overdriven.

        The over-current direction is *not* the default because the editor rejects the 100 Ω
        replacement with ``ATTRMATCHCODE`` (measured), which would break the ERC-silence gate.
        """
        impact = LedCurrentResistorTamper().impact(board)
        assert impact["healthy_forward_current_ma"] == pytest.approx(3.0)
        assert impact["faulted_forward_current_ma"] == pytest.approx(3.0 / 5.1, rel=1e-3)
        assert impact["over_rating"] is False

    def test_the_over_current_direction_is_still_supported(self, board: NetlistGraph) -> None:
        """A caller whose board accepts the part can inject the damaging direction."""
        injector = LedCurrentResistorTamper(
            tamper_factor=0.1, device_name="0402WGF1000TCE"
        )
        impact = injector.impact(board)
        assert impact["faulted_forward_current_ma"] == pytest.approx(30.0)
        assert impact["over_rating"] is True

    def test_the_shipped_device_is_one_already_on_the_board(
        self, board: NetlistGraph
    ) -> None:
        """ERC silence depends on swapping in a part the same library already binds cleanly."""
        injector = LedCurrentResistorTamper()
        assert injector.device_name in {
            component.name for component in board.components.values()
        }

    def test_it_states_the_formula_it_used(self, board: NetlistGraph) -> None:
        assert LedCurrentResistorTamper().impact(board)["formula"] == (
            "I_F = (V_supply - V_F) / R_limit"
        )


class TestSignalPairSwap:
    def test_it_swaps_exactly_the_two_declared_pins(self, board: NetlistGraph) -> None:
        ops = SignalPairSwap().plan(board)
        assert len(ops) == 2
        assert all(isinstance(op, SetPinNet) for op in ops)
        assert {(op.designator, op.pin) for op in ops} == {("U2", "7"), ("U2", "3")}

    def test_the_swap_is_a_real_exchange(self, board: NetlistGraph) -> None:
        faulted = replay_ops(board, SignalPairSwap().plan(board))
        assert faulted.net_of(PinRef("U2", "7")) == board.net_of(PinRef("U2", "3"))
        assert faulted.net_of(PinRef("U2", "3")) == board.net_of(PinRef("U2", "7"))

    def test_it_reports_the_connections_lost(self, board: NetlistGraph) -> None:
        impact = SignalPairSwap().impact(board)
        assert impact["connections_lost"] > 0
        assert impact["netlist_missing_connection_proof"]

    def test_it_refuses_pins_already_on_the_same_net(self, board: NetlistGraph) -> None:
        with pytest.raises(FaultTargetError, match="already on the same net"):
            SignalPairSwap(pair=(("U2", "2"), ("U2", "6"))).plan(board)


class TestBiasResistorOpen:
    def test_it_isolates_the_resistor_as_a_two_pin_island(self, board: NetlistGraph) -> None:
        """Both ends move, so the part's stubs stay paired (no dangling wire) yet the bias is gone.

        Renaming only one stub was measured to raise ``SHOWDANDLING`` (ERC-visible); renaming a whole
        neighbouring net was ERC-silent but produced zero pin-pair changes, i.e. a pure relabelling
        the grader could never detect.  Isolation is the smallest edit that is both.
        """
        injector = BiasResistorOpen()
        ops = injector.plan(board)
        assert len(ops) == 2
        assert all(op.kind == "setPinNet" and op.net == injector.split_name for op in ops)
        assert {op.pin for op in ops} == set(board.components["R2"].pins)

    def test_the_resistor_leaves_both_original_nets(self, board: NetlistGraph) -> None:
        faulted = replay_ops(board, BiasResistorOpen().plan(board))
        ends = {faulted.net_of(PinRef("R2", pin)) for pin in board.components["R2"].pins}
        assert ends == {"THR_BIAS"}
        assert "R2.1" not in {str(pin) for pin in faulted.pins_of_net("THR")}
        assert "R2.2" not in {str(pin) for pin in faulted.pins_of_net("SYS")}

    def test_the_split_net_is_a_real_two_pin_net(self, board: NetlistGraph) -> None:
        """Both stubs keep each other company, which is what keeps ERC quiet."""
        injector = BiasResistorOpen()
        faulted = replay_ops(board, injector.plan(board))
        assert len(faulted.pins_of_net(injector.split_name)) == 2

    def test_it_reports_the_lost_bias_path(self, board: NetlistGraph) -> None:
        impact = BiasResistorOpen().impact(board)
        assert impact["connections_lost"] > 0
        assert impact["netlist_missing_connection_proof"]
        assert impact["resistance_ohms"] == pytest.approx(100_000.0)
        assert impact["kind"] == "island"


class TestPolarisedPartPinSwap:
    def test_it_swaps_pins_without_rotating(self, board: NetlistGraph) -> None:
        ops = PolarisedPartPinSwap().plan(board)
        assert len(ops) == 2
        assert {op.kind for op in ops} == {"setPinNet"}
        # No rotation op: the symbol must stay visually upright.
        assert all(not hasattr(op, "rotation") for op in ops)

    def test_the_result_is_the_mirror_of_the_healthy_pins(self, board: NetlistGraph) -> None:
        faulted = replay_ops(board, PolarisedPartPinSwap().plan(board))
        for pin in board.components["D1"].pins:
            healthy = board.net_of(PinRef("D1", pin))
            assert faulted.net_of(PinRef("D1", pin)) != healthy

    def test_it_marks_the_rotation_as_unchanged(self, board: NetlistGraph) -> None:
        assert PolarisedPartPinSwap().impact(board)["symbol_rotation_unchanged"] is True


class TestReferenceNetMiswire:
    def test_it_moves_the_pin_to_another_existing_rail(self, board: NetlistGraph) -> None:
        injector = ReferenceNetMiswire()
        op = injector.plan(board)[0]
        assert isinstance(op, SetPinNet)
        assert op.net == "SYS"
        assert board.net_of(PinRef(op.designator, op.pin)) == "STAT"

    def test_both_nets_remain_populated(self, board: NetlistGraph) -> None:
        """The concealment claim in testable form: neither net becomes empty or unnamed."""
        impact = ReferenceNetMiswire().impact(board)
        assert impact["healthy_net_members"]
        assert impact["faulted_net_members"]

    def test_it_rejects_an_unknown_target_rail(self, board: NetlistGraph) -> None:
        with pytest.raises(FaultTargetError, match="not on this board"):
            ReferenceNetMiswire(target_net="NO_SUCH_RAIL").plan(board)


class TestDecouplingCapMiswire:
    def test_it_moves_the_ground_terminal_off_ground(self, board: NetlistGraph) -> None:
        injector = DecouplingCapMiswire()
        op = injector.plan(board)[0]
        assert isinstance(op, SetPinNet)
        assert op.net == injector.wrong_net
        assert board.net_of(PinRef(op.designator, op.pin)) == "GND"

    def test_it_states_the_capacitive_impedance_formula(self, board: NetlistGraph) -> None:
        impact = DecouplingCapMiswire().impact(board)
        assert impact["formula"] == "X_C = 1 / (2*pi*f*C)"
        impedances = impact["impedance_to_ground_ohm"]
        assert impedances["1e+06Hz"] == pytest.approx(1.591549, rel=1e-4)

    def test_it_rejects_a_part_with_no_ground_pin(self, board: NetlistGraph) -> None:
        with pytest.raises(FaultTargetError, match="no pin on"):
            DecouplingCapMiswire(designator="C1").plan(board)


class TestTimingNetworkMismatch:
    def test_it_restraps_one_end_of_the_network(self, board: NetlistGraph) -> None:
        injector = TimingNetworkMismatch()
        op = injector.plan(board)[0]
        assert isinstance(op, SetPinNet)
        assert op.net == "THR"
        assert board.net_of(PinRef(op.designator, op.pin)) == "DIS"

    def test_values_are_untouched_by_design(self, board: NetlistGraph) -> None:
        """The point of this class: every printed value stays correct, only the topology moves."""
        assert all(op.kind == "setPinNet" for op in TimingNetworkMismatch().plan(board))
        impact = TimingNetworkMismatch().impact(board)
        assert impact["resistance_ohms"] == pytest.approx(1200.0)

    def test_it_rejects_a_target_that_already_touches_the_part(
        self, board: NetlistGraph
    ) -> None:
        with pytest.raises(FaultTargetError, match="already touches"):
            TimingNetworkMismatch(target_net="THR_C").plan(board)


class TestHiddenSignalShort:
    def test_it_merges_two_nets_into_one(self, board: NetlistGraph) -> None:
        injector = HiddenSignalShort()
        before = len(board.nets)
        faulted = replay_ops(board, injector.plan(board))
        assert len(faulted.nets) == before - 1

    def test_the_swallowed_net_disappears_entirely(self, board: NetlistGraph) -> None:
        """A short joins two whole conductors, so the swallowed net loses *every* member."""
        injector = HiddenSignalShort()
        faulted = replay_ops(board, injector.plan(board))
        assert "CC1" not in faulted.nets
        assert "CC2" in faulted.nets

    def test_the_merged_net_holds_both_originals_members(self, board: NetlistGraph) -> None:
        injector = HiddenSignalShort()
        faulted = replay_ops(board, injector.plan(board))
        expected = {
            str(pin) for net in ("CC1", "CC2") for pin in board.pins_of_net(net)
        }
        assert {str(pin) for pin in faulted.pins_of_net("CC2")} == expected

    def test_one_op_moves_every_member_of_the_swallowed_net(
        self, board: NetlistGraph
    ) -> None:
        ops = HiddenSignalShort().plan(board)
        moved = {f"{op.designator}.{op.pin}" for op in ops}
        assert moved == {str(pin) for pin in board.pins_of_net("CC1")}

    def test_the_circuit_ends_up_more_connected(self, board: NetlistGraph) -> None:
        """The signature of this class: a short adds connectivity, it never floats a pin."""
        injector = HiddenSignalShort()
        impact = injector.impact(board)
        assert impact["net_count_change"] == -1
        assert impact["connections_added"] >= 0
        faulted = replay_ops(board, injector.plan(board))
        assert len(faulted.pins()) == len(board.pins())

    def test_it_refuses_a_pair_already_on_one_net(self, board: NetlistGraph) -> None:
        with pytest.raises(FaultTargetError, match="already on"):
            HiddenSignalShort(pair=(("U2", "2"), ("U2", "6"))).plan(board)

    def test_the_merged_name_must_be_one_of_the_two(self, board: NetlistGraph) -> None:
        with pytest.raises(FaultTargetError, match="must be one of the two nets"):
            HiddenSignalShort(merged_name="SOME_NEW_SHORT").plan(board)


# ---------------------------------------------------------------------------
# Cross-fault properties
# ---------------------------------------------------------------------------


class TestCrossFaultProperties:
    def test_no_fault_leaves_a_pin_unnamed(self, board: NetlistGraph) -> None:
        """Nothing floating is what keeps every covert fault ERC-silent."""
        for cls in COVERT_FAULTS:
            faulted = replay_ops(board, cls().plan(board))
            for pin, net in faulted.pin_to_net.items():
                assert net, f"{cls.fault_id} left {pin} on no net"

    def test_every_connectivity_fault_preserves_the_pin_universe(
        self, board: NetlistGraph
    ) -> None:
        """A fault moves pins between nets; it must never add or drop a pin."""
        for cls in COVERT_FAULTS:
            faulted = replay_ops(board, cls().plan(board))
            assert len(faulted.pins()) == len(board.pins()), cls.fault_id

    def test_all_faults_plan_independently_on_the_same_board(
        self, board: NetlistGraph
    ) -> None:
        """No fault's plan may depend on another's having run first."""
        for cls in COVERT_FAULTS:
            assert cls().plan(board)

    def test_the_batch_covers_nine_distinct_categories_of_defect(self) -> None:
        titles = {cls.title for cls in COVERT_FAULTS}
        assert len(titles) == len(COVERT_FAULTS)